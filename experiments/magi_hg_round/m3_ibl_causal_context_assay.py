"""Fit and score the three locked neural/behavior comparisons, without I/O."""
from dataclasses import dataclass
from math import comb

import numpy as np

from . import m3_ibl_abc_context as cx, m3_ibl_abc_neural as neural
from . import m3_ibl_launch as legacy, m3_ibl_short_assay as short

_need = cx._require
HORIZONS = (500, 5000, 30000)


@dataclass(frozen=True)
class Ridge:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    mean: np.ndarray

    def effect(self, values):
        return ((values - self.center) / self.scale) @ self.weight


@dataclass(frozen=True)
class NeuralFit:
    chart: legacy.ChartFit
    bias: np.ndarray
    quarter: tuple[Ridge, Ridge]


def phase_behavior(raw, start, end):
    """Clip already validated streams independently; neither trial end nor future wheel is an input."""
    def bounds(t):
        a, b = np.searchsorted(t, (start, end), side="left")
        return slice(a, b)

    wi = bounds(raw["wheel_t"])
    return {"wheel_t": raw["wheel_t"][wi], "wheel_x": raw["wheel_x"][wi],
            "trials": {k: t[bounds(t)] for k, t in raw["trials"].items()}}


def physical_targets(bins, origins):
    tail = legacy._region_counts(bins.coarse)[origins + 29] / 20.0
    return np.concatenate((short.targets(bins, origins), tail[:, None]), axis=1)


def calibrate_neural(train, policy):
    chart = legacy._chart_fit(train.coarse, 1000, 2, policy["ridge_relative"], policy["rho_max_at_1s"])
    origins, states, means = legacy._fit_states(legacy._chart_project(chart, train.coarse, 1000), 1000, 30)
    _need(np.array_equal(origins, np.arange(1, 151)), "Fit origins differ from the locked assay")
    targets = physical_targets(train, origins)
    anchor = neural._base_arrays(chart, states, means, HORIZONS)
    residual = targets - anchor
    bias = residual.mean(axis=0)
    design = short.seconds_design(train)[origins - 1]
    heads = tuple(Ridge(*cx._ridge_fit(design[:, r], residual[:, :2, r], "250 ms parity")) for r in range(2))
    fit = NeuralFit(chart, bias, heads)
    coarse = anchor + bias
    quarter = quarter_forecast(fit, coarse, design)
    return fit, origins, targets, matched_backbone(coarse, quarter)


def quarter_forecast(fit, coarse, design):
    return coarse[:, :2] + np.stack([h.effect(design[:, r]) for r, h in enumerate(fit.quarter)], axis=2)


def matched_backbone(coarse, quarter):
    return np.concatenate((quarter[:, :1], coarse[:, 1:]), axis=1)


def neural_forecast(fit, calibration, evaluation):
    z_cal = legacy._chart_project(fit.chart, calibration.coarse, 1000)
    z_eval = legacy._chart_project(fit.chart, evaluation.coarse, 1000)
    origins, states, means = legacy._eval_states(z_cal, z_eval, 1000, 30)
    _need(np.array_equal(origins, np.arange(151)), "Evaluation origins differ from the locked assay")
    coarse = neural._base_arrays(fit.chart, states, means, HORIZONS) + fit.bias
    design = np.concatenate((short.seconds_design(calibration)[-1:], short.seconds_design(evaluation)[origins[1:] - 1]))
    return origins, coarse, quarter_forecast(fit, coarse, design)


def fit_context(train, residual, target):
    """Use the pre-existing M3 placebo transformations, only on fit rows."""
    values = train.values
    rows = len(values)
    residual = residual.reshape(rows, -1)
    cases = {"C1": (train.wheel, residual), "C2": (values, residual),
             "behavior_only": (values, target.reshape(rows, -1)),
             "C2_time_shift": (np.roll(values, cx.PLACEBO_SHIFT_ORIGINS, axis=0), residual),
             "C2_within_phase_wheel": (cx._within_phase_wheel_placebo(values, train.phase), residual)}
    return {key: Ridge(*cx._ridge_fit(design, y, key)) for key, (design, y) in cases.items()}


def forecast_context(base, heads, context):
    result = {"C0": base}
    values = context.values
    for arm, head in heads.items():
        effect = head.effect(context.wheel if arm == "C1" else values)
        result[arm] = ((effect + head.mean).reshape(base.shape) if arm == "behavior_only"
                       else base + effect.reshape(base.shape))
    return result


def audit_prefix(fit, heads, cal, phase, ids, behavior, origins, clean, base, predicted, support_start, cs):
    start, end = phase["span"]
    ts, labels = phase["times"], phase["clusters"]
    checks = []
    for offset in cs:
        cut = start + offset
        through = origins <= cut
        _need(origins[offset] == cut, "Prefix cut must be a forecast origin")

        keep = ts < cut
        bin_prefix = short.bin_panel(ts[keep], labels[keep], ids, (start, end))
        _, coarse, quarter = neural_forecast(fit, cal, bin_prefix)
        neural_prefix = forecast_context(matched_backbone(coarse, quarter), heads, clean)
        earlier = phase_behavior(behavior, support_start, cut)
        wheel = cx.make_context({**behavior, "wheel_t": earlier["wheel_t"], "wheel_x": earlier["wheel_x"]}, origins, support_start)
        task = cx.make_context({**behavior, "trials": earlier["trials"]}, origins, support_start)
        variants = {"neural": neural_prefix, "wheel": forecast_context(base, heads, wheel),
                    "task": forecast_context(base, heads, task)}
        prefix_deltas = {k: {a: float(np.max(np.abs(predicted[a][through] - p[through]))) for a, p in v.items()}
                         for k, v in variants.items()}
        dropped = {"neural_events": int((~keep).sum()), "wheel_samples": len(behavior["wheel_t"]) - len(earlier["wheel_t"]),
                   "task_events": sum(len(t) - len(earlier["trials"][k]) for k, t in behavior["trials"].items())}
        _need(cx._rows_equal(clean, wheel, through) and cx._rows_equal(clean, task, through)
              and all(d == 0.0 for arms in prefix_deltas.values() for d in arms.values())
              and all(n > 0 for n in dropped.values()), "A real suffix leaked into a context or forecast prefix, or was not exercised")

        # Delivered changes separately witness all three feature/response paths.
        added = short.bin_panel(np.r_[ts, np.full(32, cut - .125)],
                                np.r_[labels, np.full(32, ids[0], dtype=labels.dtype)], ids, (start, end))
        _, plus_coarse, plus_quarter = neural_forecast(fit, cal, added)
        spike_change = matched_backbone(plus_coarse, plus_quarter) - base
        spike_delta = float(np.max(np.abs(spike_change[offset])))
        candidates = np.flatnonzero(through & (clean.wheel_samples >= 2))
        _need(len(candidates) > 0, "No delivered wheel sample pair to witness the causal prefix")
        witness = int(candidates[-1])
        wheel_x = behavior["wheel_x"].copy()
        wi = int(np.searchsorted(behavior["wheel_t"], origins[witness], side="left") - 1)
        wheel_x[wi] += .5
        arrived_wheel = cx.make_context({**behavior, "wheel_x": wheel_x}, origins, support_start)
        wheel_delta = float(np.max(np.abs(clean.wheel[witness] - arrived_wheel.wheel[witness])))
        event_key = cx.TASK_KEYS[1]
        times = behavior["trials"][event_key]
        injected = cut - (.5 if clean.task[offset, 1] == .25 else .25)
        edited_events = np.concatenate((times[times < cut - 1], [injected], times[times >= cut]))
        arrived_task = cx.make_context({**behavior, "trials": {**behavior["trials"], event_key: edited_events}}, origins, support_start)
        task_delta = float(np.max(np.abs(arrived_task.task[offset] - clean.task[offset])))
        _need(not np.any(spike_change[:offset]) and spike_delta > 0 and wheel_delta > 0 and task_delta > 0
              and cx._rows_equal(clean, arrived_wheel, origins <= behavior["wheel_t"][wi])
              and cx._rows_equal(clean, arrived_task, origins < cut), "A delivered positive control was not causal or detectable")
        checks.append({"offset_s": offset, "origins_through_cut": offset + 1, "dropped": dropped,
                       "prefix_max_abs_difference_by_input_and_arm": prefix_deltas,
                       "delivered_spike_max_abs_prediction_change_hz": spike_delta,
                       "delivered_wheel_max_abs_feature_change_rad": wheel_delta,
                       "delivered_wheel_witness_offset_s": float(origins[witness] - start),
                       "delivered_task_max_abs_recency_change_s": task_delta})
    return checks


def scores(forecast, target):
    return {str(h): legacy._score(forecast[:, j], target[:, j]) for j, h in enumerate(HORIZONS)}


def stratified_scores(arms, target, context, cfg):
    has_wheel = context.wheel_samples >= 2
    moving = context.wheel[:, 1] >= cfg["net_wheel_threshold_rad"]
    masks = {f"last_{phase}": context.phase == phase for phase in cx.PHASES}
    masks.update(wheel_small=has_wheel & ~moving, wheel_displaced=has_wheel & moving, wheel_insufficient=~has_wheel)
    by_stratum = {}
    for group, mask in masks.items():
        n = int(mask.sum())
        by_stratum[group] = {"n_origins": n, "scores": {arm: scores(arms[arm][mask], target[mask]) for arm in ("C0", "C1", "C2")}
                             if n >= cfg["strata_min_origins"] else None}
    return by_stratum


def evaluate(phases, panel, behavior, reference, protocol):
    cfg, info, gates = protocol["assay"], protocol["information"], protocol["decision"]
    _need([e["horizon_ms"] for e in cfg["endpoints"]] == list(HORIZONS)
          and [e["neural_bin_ms"] for e in cfg["endpoints"]] == [250, 1000, 1000]
          and cfg["ridge_relative"] == cx.RIDGE_RELATIVE and cfg["mean_half_life_s"] == 60 and cfg["dimensions"] == 2
          and info["fit_origins_s_inclusive"] == [1, 150] and info["evaluation_origins_s_inclusive"] == [0, 150],
          "Configuration differs from the registered comparison")
    ids = sum(panel, [])
    _need(len(panel) == 2 and all(len(r) == 20 for r in panel) and len(set(ids)) == 40, "Expected two distinct 20-unit panels")
    train, cal, ev = (short.bin_panel(p["times"], p["clusters"], ids, p["span"]) for p in phases)
    fit, fit_offsets, fit_y, fit_base = calibrate_neural(train, cfg)
    eval_offsets, coarse, quarter = neural_forecast(fit, cal, ev)
    y = physical_targets(ev, eval_offsets)
    parity = {b: {str(h): abs(legacy._score(p[:, j], y[:, j])["matched_mse_hz2"] - reference[b][str(h)]["matched_mse_hz2"])
                  for j, h in enumerate(HORIZONS[:2])} for b, p in (("1000", coarse), ("250", quarter))}
    _need(all(delta <= gates["short_c0_parity_atol_hz2"] for arm in parity.values() for delta in arm.values()),
          "Neural-only predictions no longer match the archived short assay")
    normalized = cx._normalized_behavior(behavior)
    fs, fe = phases[0]["span"]
    cs, ce = phases[1]["span"]
    es, ee = phases[2]["span"]
    _need(fe - fs == ce - cs == ee - es == 180 and fe + 60 == cs and ce == es,
          "Fixed fit, embargo, calibration, or evaluation span changed")
    fit_context_rows = cx.make_context(phase_behavior(normalized, fs, fe), fs + fit_offsets, fs)
    eval_stream = phase_behavior(normalized, cs, ee)
    eval_context_rows = cx.make_context(eval_stream, es + eval_offsets, cs)
    heads = fit_context(fit_context_rows, fit_y - fit_base, fit_y)
    base = matched_backbone(coarse, quarter)
    arms = forecast_context(base, heads, eval_context_rows)
    audits = audit_prefix(fit, heads, cal, phases[2], ids, eval_stream, es + eval_offsets, eval_context_rows,
                          base, arms, cs, info["prefix_cuts_s"])
    return {"exact_unit_bin_conservation": True, "short_c0_parity_abs_mse_hz2": parity,
            "fit_origins": len(fit_offsets), "evaluation_origins": len(eval_offsets),
            "arms": {key: scores(value, y) for key, value in arms.items()},
            "strata": stratified_scores(arms, y, eval_context_rows, info), "prefix": audits,
            "wheel_sample_coverage": {"fit": int((fit_context_rows.wheel_samples >= 2).sum()),
                                      "evaluation": int((eval_context_rows.wheel_samples >= 2).sum())}}


def _paired(reference, challenger):
    rel = [(a - b) / a if a > 0 else None for a, b in zip(reference, challenger, strict=True)]
    wins = sum(b < a for a, b in zip(reference, challenger, strict=True))
    nonzero = sum(b != a for a, b in zip(reference, challenger, strict=True))
    valid = bool(rel) and None not in rel
    return {"wins": wins, "nonzero_pairs": nonzero, "per_mouse_relative_gain": rel,
            "equal_mouse_mean_relative_gain": float(np.mean(rel)) if valid else None,
            "worst_mouse_relative_gain": min(rel) if valid else None,
            "descriptive_one_sided_sign_p": sum(comb(nonzero, k) for k in range(wins, nonzero + 1)) / 2**nonzero if nonzero else None}


def verdict(rows, cfg):
    scored = [a for a in rows if a["engineering_pass"]]
    complete = len(scored) == len(rows) and [a["subject"] for a in scored] == cfg["cohort_order"]
    gates = cfg["decision"]
    endpoints = {}
    for endpoint in cfg["assay"]["endpoints"]:
        h = str(endpoint["horizon_ms"])
        mse = {arm: [a["assay"]["arms"][arm][h]["matched_mse_hz2"] for a in scored] for arm in cfg["assay"]["arms"]}
        means = {k: float(np.mean(values)) if values else None for k, values in mse.items()}
        pair = {arm: _paired(mse["C0"], mse[arm]) for arm in ("C1", "C2")}
        c2 = pair["C2"]
        c2_gain = c2["equal_mouse_mean_relative_gain"]
        better = {key: means[key] - means["C2"] if scored else None
                  for key in ("behavior_only", "C2_time_shift", "C2_within_phase_wheel")}
        supports = bool(complete and c2_gain is not None and c2_gain >= gates["min_equal_mouse_relative_gain"]
                        and c2["wins"] >= gates["required_pairwise_wins"] and all(better[c] > 0 for c in gates["required_controls"]))
        guard = bool(complete and c2_gain is not None and c2_gain >= -gates["max_mean_guard_loss"]
                     and c2["worst_mouse_relative_gain"] >= -gates["max_single_mouse_guard_loss"])
        endpoints[h] = {"name": endpoint["name"], "n_scored": len(scored), "mean_mse_hz2": means,
                        "paired_vs_C0": pair, "control_minus_C2_mean_mse_hz2": better,
                        "passed": guard if endpoint["name"] == "engineering_guard" else supports}
    return {"engineering_complete": complete, "scored_subjects": [a["subject"] for a in scored], "endpoints": endpoints,
            "primary_replication_supported": endpoints[str(gates["primary_horizon_ms"])]["passed"],
            "policy": {"short_250_ms_candidate": "unchanged", "5_to_30_s_1s_C0_default": "unchanged", "behavior_promotion": "none"}}
