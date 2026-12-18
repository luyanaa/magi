"""The M3-v2 d=2/C0 short contrast, without fitting any unregistered arms."""
from dataclasses import dataclass
from math import comb

import numpy as np

from . import m3_ibl_launch as v1, m3_ibl_abc_neural as v2

_need = v1._require


@dataclass(frozen=True)
class Bins:
    coarse: np.ndarray
    quarter: np.ndarray


def bin_panel(times, clusters, ids, span):
    coarse = v1._unit_counts(times, clusters, ids, v1._phase_edges(*span, 1000))
    quarter = v1._unit_counts(times, clusters, ids, v1._phase_edges(*span, 250))
    v1._check_conservation(quarter, coarse, 250)
    return Bins(coarse, quarter)


def seconds_design(bins):
    regional_hz = v1._region_counts(bins.quarter).reshape(-1, 4, 2) / 5.0
    within = regional_hz - regional_hz.mean(axis=1, keepdims=True)
    return np.einsum("sbr,bt->srt", within, v2._contrast_space(4))


def targets(bins, origins):
    """The exact [t,t+.5s) and [t+4s,t+5s) regional spike rates."""
    quarter = v1._region_counts(bins.quarter)
    half = (quarter[4 * origins] + quarter[4 * origins + 1]) / 10.0
    one = v1._region_counts(bins.coarse)[origins + 4] / 20.0
    return np.stack((half, one), axis=1)


@dataclass(frozen=True)
class Fit:
    chart: v1.ChartFit
    center: np.ndarray
    scale: np.ndarray
    bias: np.ndarray
    weights: np.ndarray


def locked_fit(bins, cfg):
    chart = v1._chart_fit(bins.coarse, 1000, 2, cfg["ridge_relative"], cfg["rho_max_at_1s"])
    # The 30 s grid limit defines M3-v2 origins even though this repeat scores only two horizons.
    origins, states, means = v1._fit_states(v1._chart_project(chart, bins.coarse, 1000), 1000, 30)
    _need(np.array_equal(origins, np.arange(1, 151)), "Fit origin grid differs from M3-v2")
    base = v2._base_arrays(chart, states, means, tuple(cfg["horizons_ms"]))
    error = targets(bins, origins) - base
    design = seconds_design(bins)[origins - 1]
    center, scale, weights = [], [], []
    bias = error.mean(axis=0)
    for region in range(2):
        mat = design[:, region]
        c, s = v2._standardize_fit(mat)
        mat = (mat - c) / s
        gram = mat.T @ mat + cfg["ridge_relative"] * len(mat) * np.eye(mat.shape[1])
        weights.append(np.linalg.solve(gram, mat.T @ (error[:, :, region] - bias[:, region])))
        center.append(c)
        scale.append(s)
    return Fit(chart, np.asarray(center), np.asarray(scale), bias, np.asarray(weights))


def forecast(fit, calibration, evaluation, horizons):
    z_cal = v1._chart_project(fit.chart, calibration.coarse, 1000)
    z_eval = v1._chart_project(fit.chart, evaluation.coarse, 1000)
    origins, states, means = v1._eval_states(z_cal, z_eval, 1000, 30)
    _need(np.array_equal(origins, np.arange(151)), "Evaluation origin grid differs from M3-v2")
    coarse = v2._base_arrays(fit.chart, states, means, tuple(horizons)) + fit.bias
    design = np.concatenate((seconds_design(calibration)[-1:], seconds_design(evaluation)[origins[1:] - 1]))
    delta = np.einsum("nrf,rfh->nhr", (design - fit.center) / fit.scale, fit.weights)
    return origins, {"1000": coarse, "250": coarse + delta}


def prefix_controls(fit, cal, phase, ids, spec, clean):
    span, times, labels = phase["span"], phase["times"], phase["clusters"]
    checks = []
    for offset in spec["prefix_cuts_s"]:
        cutoff = span[0] + offset
        retained = times < cutoff
        truncated = bin_panel(times[retained], labels[retained], ids, span)
        _, prefix = forecast(fit, cal, truncated, spec["horizons_ms"])
        clean_delta = {arm: float(np.max(np.abs(p[:offset + 1] - prefix[arm][:offset + 1])))
                       for arm, p in clean.items()}
        augmented = bin_panel(np.r_[times, np.full(32, cutoff - .125)],
                              np.r_[labels, np.full(32, ids[0], dtype=labels.dtype)], ids, span)
        _, positive = forecast(fit, cal, augmented, spec["horizons_ms"])
        received_delta = {arm: float(np.max(np.abs(p[offset] - positive[arm][offset])))
                          for arm, p in clean.items()}
        _need((~retained).any() and all(v == 0 for v in clean_delta.values()) and all(v > 0 for v in received_delta.values()),
              f"Real cutoff +{offset}s was leaking or insensitive")
        checks.append({"cut_s_relative": offset, "origins_compared": offset + 1,
                       "actual_events_held_out": int((~retained).sum()), "prefix_max_abs_difference": clean_delta,
                       "past_event_positive_control_max_abs_difference": received_delta})
    return checks


def evaluate(phases, panel, cfg):
    _need(cfg["bins_ms"] == [1000, 250] and cfg["horizons_ms"] == [500, 5000]
          and cfg["fit_origins_s_inclusive"] == [1, 150] and cfg["evaluation_origins_s_inclusive"] == [0, 150]
          and cfg["mean_half_life_s"] == 60 and cfg["rho_max_at_1s"] == .995 and cfg["ridge_relative"] == .01,
          "Short scoring differs from the frozen M3-v2 readout")
    ids = [i for region in panel for i in region]
    _need(len(panel) == 2 and all(len(r) == 20 for r in panel) and len(set(ids)) == 40, "Expected two disjoint 20-unit groups")
    train, cal, ev = (bin_panel(p["times"], p["clusters"], ids, p["span"]) for p in phases)
    fit = locked_fit(train, cfg)
    origins, predictions = forecast(fit, cal, ev, cfg["horizons_ms"])
    checks = prefix_controls(fit, cal, phases[2], ids, cfg, predictions)
    y = targets(ev, origins)
    return {"paired_eval_origins": len(origins), "paired_fit_origins": 150, "exact_per_unit_count_conservation": True,
            "causal_prefix": checks, "shared_ar_poles_1s": fit.chart.poles.tolist(),
            "arms": {arm: {str(h): v1._score(pred[:, i], y[:, i]) for i, h in enumerate(cfg["horizons_ms"])}
                     for arm, pred in predictions.items()}}


def verdict(rows, cfg, enrollment_complete):
    thresholds = cfg["decision"]
    all_scored = enrollment_complete and len(rows) == cfg["enrollment"]["required_targets"] and all(r.get("engineering_pass") for r in rows)
    endpoints = {}
    for horizon in cfg["assay"]["horizons_ms"]:
        h = str(horizon)
        pairs = []
        for row in rows:
            if not row.get("engineering_pass"):
                continue
            a, b = (row["assay"]["arms"][key][h]["matched_mse_hz2"] for key in ("1000", "250"))
            pairs.append({"subject": row["subject"], "mse_1000": a, "mse_250": b, "win": b < a,
                          "relative_gain": (a - b) / a if a > 0.0 else None})
        gains = [p["relative_gain"] for p in pairs if p["relative_gain"] is not None]
        mean = float(np.mean(gains)) if gains and len(gains) == len(pairs) else None
        wins, nonzero = sum(p["win"] for p in pairs), sum(p["mse_250"] != p["mse_1000"] for p in pairs)
        endpoints[h] = {"paired": pairs, "wins": wins, "n_scored": len(pairs), "equal_mouse_mean_relative_gain": mean,
                        "equal_mouse_mean_mse_gain_hz2": float(np.mean([p["mse_1000"] - p["mse_250"] for p in pairs])) if pairs else None,
                        "worst_mouse_relative_gain": min(gains) if gains else None,
                        "nonzero_pairs": nonzero,
                        "descriptive_one_sided_sign_p": sum(comb(nonzero, k) for k in range(wins, nonzero + 1)) / 2**nonzero if nonzero else None}
    primary = endpoints[str(cfg["assay"]["primary_ms"])]
    guard = endpoints[str(cfg["assay"]["safety_ms"])]
    supported = bool(all_scored and primary["equal_mouse_mean_relative_gain"] is not None
                     and primary["wins"] >= thresholds["required_wins"]
                     and primary["equal_mouse_mean_relative_gain"] >= thresholds["min_equal_mouse_relative_gain"])
    guard_pass = bool(all_scored and guard["equal_mouse_mean_relative_gain"] is not None
                      and guard["equal_mouse_mean_relative_gain"] >= -thresholds["max_equal_mouse_relative_guard_loss"]
                      and guard["worst_mouse_relative_gain"] >= -thresholds["max_single_mouse_relative_guard_loss"])
    return {"engineering_complete": all_scored, "endpoints": endpoints,
            "primary_short_repeat_supported": supported, "technical_5s_guard_pass": guard_pass,
            "decision": ("short_repeat_with_guard" if guard_pass else "short_repeat_only_keep_1s_for_5s") if supported
                        else ("not_supported" if all_scored else "incomplete_no_replication_claim")}
