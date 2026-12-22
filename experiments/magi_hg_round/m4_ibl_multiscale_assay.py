"""Locked deterministic multiscale gate over the M3 250 ms and 1 s C0 arms."""
from __future__ import annotations

from math import comb

import numpy as np

from . import m3_ibl_launch as v1, m3_ibl_short_assay as short

_need = v1._require
INNER_S = 1.0
OUTER_S = 5.0
LOCKED_HEADS_MS = (500, 5000)


def weight(horizon_s):
    """Return the frozen C1 smoothstep weight, exactly 1 at h<=1 and 0 at h>=5."""
    values = np.asarray(horizon_s, dtype=np.float64)
    _need(values.ndim <= 1 and np.isfinite(values).all() and (values >= 0.0).all(),
          "Gate horizons must be finite nonnegative seconds")
    if values.ndim == 0:
        h = float(values)
        if h <= INNER_S:
            return 1.0
        if h >= OUTER_S:
            return 0.0
        u = (h - INNER_S) / (OUTER_S - INNER_S)
        return float(1.0 - 3.0 * u * u + 2.0 * u * u * u)
    u = (values - INNER_S) / (OUTER_S - INNER_S)
    middle = 1.0 - 3.0 * u * u + 2.0 * u * u * u
    return np.where(values <= INNER_S, 1.0, np.where(values >= OUTER_S, 0.0, middle))


def blend(short_prediction, local_causal_prediction, horizon_s):
    """Blend two locked arms; endpoints are bitwise construction identities."""
    left = np.asarray(short_prediction, dtype=np.float64)
    right = np.asarray(local_causal_prediction, dtype=np.float64)
    _need(left.shape == right.shape and left.ndim == 2 and left.shape[1] == 2,
          "Both gate arms must be paired two-region forecasts")
    _need(np.isfinite(left).all() and np.isfinite(right).all(),
          "Gate inputs must be finite")
    w = weight(horizon_s)
    return w * left + (1.0 - w) * right


def targets(bins, origins):
    """The exact [t,t+.5s) and [t+4s,t+5s) regional spike rates."""
    quarter = v1._region_counts(bins.quarter)
    half = (quarter[4 * origins] + quarter[4 * origins + 1]) / 10.0
    one = v1._region_counts(bins.coarse)[origins + 4] / 20.0
    return np.stack((half, one), axis=1)


def _endpoint_audit(gated, short_arm, local_arm, horizon_ms, expected_identity):
    return {
        "weight": weight(horizon_ms / 1000.0),
        "max_abs_difference_from_250ms": float(np.max(np.abs(gated - short_arm))),
        "max_abs_difference_from_1s": float(np.max(np.abs(gated - local_arm))),
        "exact_250ms_identity": bool(np.array_equal(gated, short_arm)),
        "exact_1s_identity": bool(np.array_equal(gated, local_arm)),
        "expected_identity": expected_identity,
    }


def descriptive_table(cfg):
    _need(cfg["gate"]["inner_s"] == INNER_S and cfg["gate"]["outer_s"] == OUTER_S,
          "The frozen gate boundaries changed")
    rows = []
    for h in cfg["gate"]["descriptive_horizons_s"]:
        h = float(h)
        _need(INNER_S <= h <= OUTER_S, "A descriptive gate point escaped the locked interval")
        if h <= INNER_S:
            role = "inner boundary: no locked 250 ms residual head for a 1 s target"
        elif h >= OUTER_S:
            role = "outer boundary: w=0 construction identity to the 1 s arm"
        else:
            role = "interior: weight described only; no registered 250 ms head"
        rows.append({"horizon_s": h, "weight": weight(h), "scored": False, "role": role})
    return rows


def evaluate(phases, panel, cfg):
    _need(cfg["bins_ms"] == [1000, 250] and cfg["horizons_ms"] == [500, 5000]
          and cfg["primary_ms"] == 500 and cfg["safety_ms"] == 5000
          and cfg["fit_origins_s_inclusive"] == [1, 150]
          and cfg["evaluation_origins_s_inclusive"] == [0, 150]
          and cfg["mean_half_life_s"] == 60 and cfg["rho_max_at_1s"] == .995
          and cfg["ridge_relative"] == .01 and cfg["gate"]["inner_s"] == 1.0
          and cfg["gate"]["outer_s"] == 5.0,
          "Multiscale scoring differs from the frozen gate or M3-v2 readout")
    ids = [i for region in panel for i in region]
    _need(len(panel) == 2 and all(len(r) == 20 for r in panel) and len(set(ids)) == 40,
          "Expected two disjoint 20-unit groups")
    train, cal, ev = (short.bin_panel(p["times"], p["clusters"], ids, p["span"]) for p in phases)
    fit = short.locked_fit(train, cfg)
    origins, predictions = short.forecast(fit, cal, ev, cfg["horizons_ms"])
    _need(np.array_equal(origins, np.arange(151)), "Evaluation origin grid differs from M3-v2")
    checks = short.prefix_controls(fit, cal, phases[2], ids, cfg, predictions)
    y = targets(ev, origins)
    gated, endpoints, arms = {}, {}, {}
    for column, horizon in enumerate(cfg["horizons_ms"]):
        key = str(horizon)
        gated[key] = blend(predictions["250"][:, column], predictions["1000"][:, column],
                           horizon / 1000.0)
        expected = "250" if horizon == 500 else "1s"
        endpoints[key] = _endpoint_audit(gated[key], predictions["250"][:, column],
                                         predictions["1000"][:, column], horizon, expected)
        arms[key] = {"1000": v1._score(predictions["1000"][:, column], y[:, column]),
                     "250": v1._score(predictions["250"][:, column], y[:, column]),
                     "gate": v1._score(gated[key], y[:, column])}
    _need(endpoints["500"]["exact_250ms_identity"] and endpoints["500"]["weight"] == 1.0
          and endpoints["5000"]["exact_1s_identity"] and endpoints["5000"]["weight"] == 0.0,
          "The locked endpoint gate is not an exact construction identity")
    return {
        "paired_eval_origins": len(origins),
        "paired_fit_origins": 150,
        "exact_per_unit_count_conservation": True,
        "causal_prefix": checks,
        "shared_ar_poles_1s": fit.chart.poles.tolist(),
        "gate": {
            "inner_s": INNER_S,
            "outer_s": OUTER_S,
            "endpoints": endpoints,
            "descriptive": descriptive_table(cfg),
            "one_second": {
                "horizon_ms": 1000,
                "status": "not_scored",
                "locked_250ms_heads_ms": list(LOCKED_HEADS_MS),
                "reason": cfg["gate"]["one_second"],
            },
        },
        "arms": arms,
    }


def verdict(rows, cfg, enrollment_complete):
    thresholds = cfg["decision"]
    required = thresholds["required_targets"]
    all_scored = bool(enrollment_complete and len(rows) == required
                      and all(row.get("engineering_pass") for row in rows))
    endpoints = {}
    for horizon in cfg["assay"]["horizons_ms"]:
        h = str(horizon)
        pairs = []
        for row in rows:
            if not row.get("engineering_pass"):
                continue
            a = row["assay"]["arms"][h]["1000"]["matched_mse_hz2"]
            b = row["assay"]["arms"][h]["gate"]["matched_mse_hz2"]
            pairs.append({"subject": row["subject"], "mse_1000": a, "mse_gate": b, "win": b < a,
                          "relative_gain": (a - b) / a if a > 0.0 else None})
        gains = [p["relative_gain"] for p in pairs if p["relative_gain"] is not None]
        mean = float(np.mean(gains)) if gains and len(gains) == len(pairs) else None
        wins = sum(p["win"] for p in pairs)
        nonzero = sum(p["mse_gate"] != p["mse_1000"] for p in pairs)
        endpoints[h] = {
            "paired": pairs, "wins": wins, "n_scored": len(pairs),
            "equal_mouse_mean_relative_gain": mean,
            "equal_mouse_mean_mse_gain_hz2": (float(np.mean([p["mse_1000"] - p["mse_gate"] for p in pairs]))
                                              if pairs else None),
            "worst_mouse_relative_gain": min(gains) if gains else None,
            "nonzero_pairs": nonzero,
            "descriptive_one_sided_sign_p": (sum(comb(nonzero, k) for k in range(wins, nonzero + 1)) / 2**nonzero
                                             if nonzero else None),
        }
    primary = endpoints[str(cfg["assay"]["primary_ms"])]
    guard = endpoints[str(cfg["assay"]["safety_ms"])]
    guard_identity = bool(all_scored and all(
        row["assay"]["gate"]["endpoints"]["5000"]["exact_1s_identity"]
        and row["assay"]["gate"]["endpoints"]["5000"]["max_abs_difference_from_1s"] == 0.0
        for row in rows))
    guard_equal = bool(all_scored and all(p["mse_gate"] == p["mse_1000"] for p in guard["paired"]))
    supported = bool(all_scored and guard_identity and guard_equal
                     and primary["equal_mouse_mean_relative_gain"] is not None
                     and primary["wins"] >= thresholds["required_wins"]
                     and primary["equal_mouse_mean_relative_gain"] >= thresholds["min_equal_mouse_relative_gain"])
    return {
        "engineering_complete": all_scored,
        "endpoints": endpoints,
        "one_second": {"status": "not_scored", "reason": cfg["assay"]["gate"]["one_second"]},
        "primary_multiscale_supported": supported,
        "technical_5s_guard_identity_verified": guard_identity,
        "technical_5s_guard_equal_mse": guard_equal,
        "guard_interpretation": "construction identity at w=0, not a non-inferiority test or new generalization",
        "decision": ("multiscale_short_repeat_supported_keep_1s_at_5s" if supported
                     else ("engineering_invariant_failed" if all_scored and not (guard_identity and guard_equal)
                           else ("not_supported_keep_1s_baseline" if all_scored
                                 else "incomplete_no_replication_claim"))),
        "automatic_promotion": "none",
    }
