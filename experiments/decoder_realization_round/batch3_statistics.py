"""Paired Batch 3 inference: origins/seeds/folds are repeated measures, not sample size."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


W46_METRICS = ("es_path", "es_norm", "mse", "r2", "joint_9d_cov90", "marginal_cov90", "std_ratio", "acf_mse", "corr_mse")
FREE_METRICS = ("es_path", "std_ratio", "vdr", "acf_mse", "corr_mse", "excess_extreme_rate")


def _pairs(rows, case, metric, ref, arm):
    groups = defaultdict(list)
    invalid = set()
    for row in rows:
        if case not in row["scores"]:
            continue
        a, b = (row["scores"][case][k] for k in (ref, arm))
        key = row["cohort"], row["cluster_id"]
        if metric not in a or metric not in b:
            invalid.add(key)
            continue
        groups[key].append((a[metric], b[metric], row["source_block"]))
    by_cohort = defaultdict(list)
    for key, vals in sorted(groups.items()):
        if key not in invalid:
            if len({r[2] for r in vals}) != 1:
                raise ValueError(f"Inconsistent bootstrap source for {key}")
            by_cohort[key[0]].append((np.mean([r[:2] for r in vals], axis=0), vals[0][2]))
    return by_cohort, len(invalid)


def _estimate(groups, reps, seed, *, blocked=False):
    """Cohort-equally-weighted means, resampling units within cohort (paired)."""
    rng = np.random.default_rng(seed)
    boot = np.zeros((reps, 2))
    point = np.zeros(2)
    for observations in groups.values():
        vals = np.asarray([r[0] for r in observations])
        point += vals.mean(axis=0)
        if blocked:
            blocks = defaultdict(list)
            for ix, (_, source) in enumerate(observations):
                blocks[source].append(ix)
            units = list(blocks.values())
            sums = np.stack([vals[idx].sum(axis=0) for idx in units])
            sizes = np.asarray([len(idx) for idx in units])
            idx = rng.integers(len(units), size=(reps, len(units)))
            boot += sums[idx].sum(axis=1) / sizes[idx].sum(axis=1, keepdims=True)
        else:
            idx = rng.integers(len(vals), size=(reps, len(vals)))
            boot += vals[idx].mean(axis=1)
    return point / len(groups), boot / len(groups)


def _interval(draws, alpha):
    return [float(v) for v in np.quantile(draws, (alpha / 2.0, 1.0 - alpha / 2.0))]


def paired(rows, case, metric, reference, arm, spec, *, family=1):
    groups, missing = _pairs(rows, case, metric, reference, arm)
    if not groups:
        return {"n_units": 0, "invalid_units": missing}
    n = sum(len(v) for v in groups.values())
    n_source = sum(len({r[1] for r in v}) for v in groups.values())
    args = (groups, spec["bootstrap_draws"], spec["bootstrap_seed"])
    point, draws = _estimate(*args)
    d = draws[:, 0] - draws[:, 1]
    out = {
        "n_units": n, "invalid_units": missing, "n_source_blocks": n_source,
        "reference": float(point[0]), "candidate": float(point[1]),
        "reference_minus_candidate": float(point[0] - point[1]),
        "ci95": _interval(d, 0.05),
    }
    if n_source != n and metric in ("es_path", "es_norm"):
        _, intervals = _estimate(*args, blocked=True)
        out["source_block_ci95"] = _interval(intervals[:, 0] - intervals[:, 1], 0.05)
    if family > 1:
        out["familywise_ci"] = _interval(d, 0.05 / family)
    if metric in ("es_path", "es_norm"):
        out["relative_gain"] = float((point[0] - point[1]) / max(abs(point[0]), 1e-12))
        relative = d / np.maximum(np.abs(draws[:, 0]), 1e-12)
        out["relative_ci95"] = _interval(relative, 0.05)
    return out


def _finite(rows, case, arm):
    obs = [r["scores"][case][arm] for r in rows if case in r["scores"]]
    finite = [v for v in obs if v["finite"]]
    return {
        "n_tasks": len(obs), "n_finite": len(finite),
        "median_vdr": float(np.median([v["vdr"] for v in finite])) if finite and "vdr" in finite[0] else None,
        "median_std_ratio": float(np.median([v["std_ratio"] for v in finite])) if finite and "std_ratio" in finite[0] else None,
    }


def summarize(rows, spec, stage):
    d54 = stage == "d5.4"
    arms = spec[stage]["arms"]
    reference = arms[0]
    focus = {"w46": W46_METRICS if d54 else ("es_path",), "free_short": FREE_METRICS, "free_180": FREE_METRICS}
    pools = defaultdict(list)
    for row in rows:
        name = f'{row["tier"]}:{row["track"]}'
        pools[name].append(row)
        pools[f'{name}:{row["cohort"]}'].append(row)
        if not d54 and row["track"] == "standard":
            pools["d6_gate"].append(row)
    result = {}
    for pool, entries in sorted(pools.items()):
        if pool == "d6_gate":
            family = len(spec[stage]["history_arms"])
        else:
            family = 1
        bucket = {"n_records": len({r["record_key"] for r in entries}), "n_tasks": len(entries)}
        for case in (*focus, "stability_180"):
            selected = [r for r in entries if case in r["scores"]]
            if not selected:
                continue
            bucket[case] = {"valid": {arm: _finite(selected, case, arm) for arm in arms}}
            if case not in focus:
                continue
            bucket[case]["pairs"] = {
                arm: {
                    m: paired(selected, case, m, reference, arm, spec, family=family)
                    for m in focus[case] if any(m in r["scores"][case][reference] for r in selected)
                }
                for arm in arms[1:]
            }
            if d54:
                strong_metrics = ("es_norm", "es_path") if case == "w46" else ("es_path",)
                bucket[case]["integrated_vs_stoch_persist"] = {
                    m: paired(selected, case, m, "StochPersist", "Integrated", spec)
                    for m in strong_metrics
                }
        if d54 and pool.count(":") == 1:
            bucket["replicates"] = {
                f"f{fold}:s{seed}": {
                    a: float(np.mean([r["scores"]["w46"][a]["es_norm"] for r in rep]))
                    if all("es_norm" in r["scores"]["w46"][a] for r in rep) else None
                    for a in arms
                }
                for fold in spec["folds"] for seed in spec["seeds"]
                if (rep := [r for r in entries if (r["fold"], r["seed"]) == (fold, seed)])
            }
        result[pool] = bucket
    return result


def d6_decision(summary, spec):
    gate = summary["d6_gate"]
    settings = spec["d6-pre"]
    by_arm = {}
    for arm in settings["history_arms"]:
        endpoints = [gate[case]["pairs"][arm].get("es_path", {}) for case in ("w46", "free_180")]
        stable = gate["stability_180"]["valid"][arm]
        fr = gate["free_180"]["valid"][arm]
        by_arm[arm] = {
            "matched_valid": all(e.get("n_units", 0) >= 2 and e["invalid_units"] == 0 for e in endpoints),
            "w46_lower_gt_zero": endpoints[0].get("familywise_ci", [0.0])[0] > 0.0,
            "free_180_lower_gt_zero": endpoints[1].get("familywise_ci", [0.0])[0] > 0.0,
            "stability": bool(stable["n_finite"] == stable["n_tasks"] and stable["median_vdr"] is not None
                              and settings["vdr_bounds"][0] <= stable["median_vdr"] <= settings["vdr_bounds"][1]
                              and fr["median_std_ratio"] is not None
                              and settings["std_ratio_bounds"][0] <= fr["median_std_ratio"] <= settings["std_ratio_bounds"][1]),
        }
    admitted = [name for name, checks in by_arm.items() if all(checks.values())]
    baseline = [gate[case]["valid"][settings["arms"][0]] for case in ("w46", "free_180", "stability_180")]
    valid = all(b["n_tasks"] > 0 and b["n_finite"] == b["n_tasks"] for b in baseline)
    decision = "GO" if valid and admitted else ("NO_GO" if valid else "INVALID_BASELINE")
    return {"decision": decision, "admitted_arms": admitted if valid else [], "checks": by_arm}
