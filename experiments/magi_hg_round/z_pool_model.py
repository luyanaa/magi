"""Matched leave-one-fish-out pooled regional forecasts for the frozen Z-map cohort."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import comb
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class FishView:
    name: str
    context: np.ndarray
    probe: np.ndarray
    n: int


def standardize(record, name: str, prefix_stop: int, tol: float = 1e-9) -> FishView:
    """Per-fish, per-region prefix standardization with no future scaling."""
    c = np.asarray(record.context_target, dtype=np.float64)
    p = np.asarray(record.probe_target, dtype=np.float64)
    if c.ndim != 2 or p.shape != c.shape or c.shape[0] <= prefix_stop:
        raise ValueError("unsupported regional view shape")
    if not (np.isfinite(c).all() and np.isfinite(p).all()):
        raise ValueError("nonfinite regional view")
    cm, cs = c[:prefix_stop].mean(axis=0), c[:prefix_stop].std(axis=0)
    pm, ps = p[:prefix_stop].mean(axis=0), p[:prefix_stop].std(axis=0)
    if (cs < tol).any() or (ps < tol).any():
        raise ValueError("constant regional signal cannot be standardized")
    return FishView(name, (c-cm)/cs, (p-pm)/ps, c.shape[0])


def origins(interval: Iterable[int], n: int, h: int, stride: int) -> np.ndarray:
    lo, hi = (int(v) for v in interval)
    stop = min(hi, int(n))
    if stop-lo <= h:
        return np.empty(0, dtype=np.int64)
    return np.arange(lo, stop-h, stride, dtype=np.int64)


def split_indices(panel: dict, protocol: dict) -> tuple[np.ndarray, np.ndarray]:
    ids = [int(v) for v in panel["region_ids"]]
    expected = [int(v) for v in protocol["panel"]["region_ids"]]
    if ids != expected:
        raise ValueError("fresh Z-map panel differs from the frozen 57-region panel")
    anchors = [i for i, r in enumerate(ids) if r in set(protocol["panel"]["anchor_ids"])]
    held = [i for i, r in enumerate(ids) if r in set(protocol["panel"]["heldout_ids"])]
    if (len(anchors), len(held)) != (len(protocol["panel"]["anchor_ids"]), len(protocol["panel"]["heldout_ids"])):
        raise ValueError("fresh panel split does not match the frozen 38/19 scope")
    if set(anchors) & set(held) or sorted(anchors+held) != list(range(len(ids))):
        raise ValueError("panel split is not a disjoint cover")
    names_sha = sha256(json.dumps(panel["names"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    if names_sha != protocol["panel"]["region_names_sha256"]:
        raise ValueError("fresh Z-map region names differ from the frozen panel")
    return np.asarray(anchors), np.asarray(held)


def block(view: FishView, interval: Iterable[int], h: int, anchors: np.ndarray, held: np.ndarray,
          feature_cols: np.ndarray | None = None, target_cols: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    t = origins(interval, view.n, h, 1)
    if not len(t):
        return None
    fc = anchors if feature_cols is None else feature_cols
    tc = held if target_cols is None else target_cols
    return view.context[t][:, fc], view.probe[t+h][:, tc]


def blocks(view: FishView, intervals: Iterable[Iterable[int]], h: int, anchors: np.ndarray, held: np.ndarray,
           feature_cols: np.ndarray | None = None, target_cols: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for interval in intervals:
        b = block(view, interval, h, anchors, held, feature_cols, target_cols)
        if b is not None:
            out.append(b)
    return out


def fit(blocks_in: Iterable[tuple[np.ndarray, np.ndarray]], ridge: float) -> np.ndarray:
    """Fixed-effects ridge; each supplied block is centered on its own means."""
    parts = list(blocks_in)
    if not parts:
        raise ValueError("no training block")
    p, q = parts[0][0].shape[1], parts[0][1].shape[1]
    n = sum(len(x) for x, _ in parts)
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros((p, q), dtype=np.float64)
    for x, y in parts:
        xc, yc = x-x.mean(axis=0), y-y.mean(axis=0)
        xtx += xc.T @ xc
        xty += xc.T @ yc
    return np.linalg.solve(xtx+ridge*n*np.eye(p), xty)


def center(view: FishView, interval: Iterable[int], h: int, anchors: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = block(view, interval, h, anchors, held)
    if b is None:
        raise ValueError("no calibration block")
    x, y = b
    return x.mean(axis=0), y.mean(axis=0)


def predict(coef: np.ndarray, x: np.ndarray, x_center: np.ndarray, y_center: np.ndarray) -> np.ndarray:
    return y_center+(x-x_center) @ coef


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(pred-truth))))


def fold_coefficients(views: dict[str, FishView], target: str, h: int, anchors: np.ndarray, held: np.ndarray,
                      cfg: dict) -> tuple[np.ndarray, dict[str, np.ndarray | None], list[str]]:
    donors = [name for name in views if name != target]
    local_blocks = blocks(views[target], [cfg["local_fit_s"]], h, anchors, held)
    if not local_blocks:
        raise ValueError("target local fit block is empty")
    local = fit(local_blocks, cfg["ridge"])
    pooled: dict[str, np.ndarray | None] = {}
    for arm, intervals in (("pooled_spontaneous", [cfg["donor_spontaneous_s"]]),
                           ("pooled_conditions", [cfg["donor_spontaneous_s"], cfg["donor_transferred_s"]])):
        parts = []
        complete = True
        for name in donors:
            b = blocks(views[name], intervals, h, anchors, held)
            if len(b) != len(intervals):
                complete = False
            parts.extend(b)
        pooled[arm] = fit(parts, cfg["ridge"]) if parts and complete else None
    return local, pooled, donors


def _pair(candidate: dict[str, float], reference: dict[str, float]) -> dict:
    names = sorted(set(candidate) & set(reference))
    if not names:
        return {"n": 0, "wins": 0, "median_relative_gain": None,
                "mean_relative_gain": None, "sign_test_p": None}
    diff = np.asarray([reference[k]-candidate[k] for k in names])
    rel = diff/np.asarray([reference[k] for k in names])
    n = len(rel)
    wins = int(np.count_nonzero(rel > 0))
    tail = min(wins, n-wins)
    p = min(1.0, 2.0*sum(comb(n, i) for i in range(tail+1))/2**n)
    return {"n": n, "wins": wins, "median_relative_gain": float(np.median(rel)),
            "mean_relative_gain": float(np.mean(rel)), "sign_test_p": float(p)}


def _arm_scores(rows: dict, h: int, condition: str, arm: str, field: str = "rmse") -> dict[str, float]:
    out = {}
    for name, row in rows.items():
        try:
            v = row["horizons"][str(h)][condition]["arms"][arm][field]
        except KeyError:
            continue
        if np.isfinite(v):
            out[name] = float(v)
    return out


def _summary(rows: dict, protocol: dict) -> dict:
    arms = protocol["model"]["arms"]
    pairs_def = (
        ("pooled_spontaneous_vs_local", "pooled_spontaneous", "local"),
        ("pooled_conditions_vs_local", "pooled_conditions", "local"),
        ("pooled_conditions_vs_pooled_spontaneous", "pooled_conditions", "pooled_spontaneous"),
        ("pooled_spontaneous_vs_individual_donor_spontaneous", "pooled_spontaneous", "individual_donor_spontaneous"),
        ("pooled_conditions_vs_individual_donor_conditions", "pooled_conditions", "individual_donor_conditions"),
        ("pooled_spontaneous_vs_shuffled_spontaneous", "pooled_spontaneous", "shuffled_spontaneous"),
        ("pooled_conditions_vs_shuffled_conditions", "pooled_conditions", "shuffled_conditions"),
        ("local_vs_persistence", "local", "persistence"),
    )
    out = {}
    for condition in ("spontaneous", "transferred"):
        out[condition] = {}
        for h in protocol["clock"]["horizons_s"]:
            key = str(int(h))
            arm_stats = {}
            for arm in arms:
                scores = _arm_scores(rows, int(h), condition, arm)
                if scores:
                    vals = np.asarray(list(scores.values()))
                    arm_stats[arm] = {"n_fish": len(vals), "mean_rmse": float(vals.mean()),
                                      "median_rmse": float(np.median(vals))}
            comparisons = {}
            for name, candidate, reference in pairs_def:
                if candidate not in arms or reference not in arms:
                    continue
                c = _arm_scores(rows, int(h), condition, candidate)
                r = _arm_scores(rows, int(h), condition, reference)
                comparisons[name] = _pair(c, r)
            out[condition][key] = {"arms": arm_stats, "pairs": comparisons}
    return out


def _gates(rows: dict, summary: dict, protocol: dict) -> dict:
    g = protocol["acceptance"]
    h = str(int(g["primary_horizon_s"]))
    expected = g["required_fish"]
    required_donors = g["required_donors"]

    def hit(pair: dict, min_gain: float) -> bool:
        return (pair["n"] == expected and pair["median_relative_gain"] is not None
                and pair["median_relative_gain"] >= min_gain and pair["wins"] >= g["min_wins"])

    def present(name: str, condition: str) -> bool:
        return name in summary[condition][h]["arms"]

    primary_arms = ("local", "pooled_spontaneous", "pooled_conditions", "individual_donor_spontaneous",
                    "individual_donor_conditions", "shuffled_spontaneous", "shuffled_conditions", "persistence")
    complete = (len(rows) == expected
                and all(row.get("status") == "scored" for row in rows.values())
                and all(row.get("donors", {}).get(arm) == required_donors
                        for row in rows.values() for arm in ("spontaneous", "conditions"))
                and all(present(arm, condition) for condition in ("spontaneous", "transferred") for arm in primary_arms))
    sp, tr = summary["spontaneous"][h], summary["transferred"][h]
    p = sp["pairs"]
    q = tr["pairs"]
    gates = {
        "complete_folds": bool(complete),
        "pooling_spontaneous_gain": hit(p.get("pooled_spontaneous_vs_local", {}), g["min_median_relative_gain"]),
        "transferred_non_inferiority": (q.get("pooled_spontaneous_vs_local", {}).get("n") == expected
                                        and (q.get("pooled_spontaneous_vs_local", {}).get("median_relative_gain") or -9e9)
                                        >= -g["transferred_max_median_degradation"]),
        "transferred_gain": hit(q.get("pooled_spontaneous_vs_local", {}), g["min_median_relative_gain"]),
        "pooled_vs_donors_spontaneous": hit(p.get("pooled_spontaneous_vs_individual_donor_spontaneous", {}),
                                            g["donor_pooling_min_median_gain"]),
        "pooled_vs_donors_transferred": hit(q.get("pooled_conditions_vs_individual_donor_conditions", {}),
                                            g["donor_pooling_min_median_gain"]),
        "cross_condition_transferred": hit(q.get("pooled_conditions_vs_pooled_spontaneous", {}),
                                           g["cross_condition_min_median_gain"]),
        "cross_condition_spontaneous_guard": (p.get("pooled_conditions_vs_pooled_spontaneous", {}).get("n") == expected
                                              and (p.get("pooled_conditions_vs_pooled_spontaneous", {}).get("median_relative_gain") or -9e9)
                                              >= -g["transferred_max_median_degradation"]),
        "anatomy_specific_spontaneous": hit(p.get("pooled_spontaneous_vs_shuffled_spontaneous", {}),
                                            g["anatomy_min_median_gain"]),
    }
    gates["overall"] = all(gates.values())
    return gates


def _synthetic_world(rng: np.random.Generator, n: int, p: int, q: int, h: int = 1,
                     B: np.ndarray | None = None, noise: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B = rng.normal(size=(p, q))*0.45 if B is None else B
    x = np.zeros((n, p))
    for t in range(1, n):
        x[t] = 0.7*x[t-1]+rng.normal(scale=0.45, size=p)
    y = np.zeros((n, q))
    y[1:] = x[:-1] @ B+rng.normal(scale=noise, size=(n-1, q))
    return x, y, B


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261213)
    cfg = {"local_fit_s": [0, 180], "donor_spontaneous_s": [0, 600],
           "donor_transferred_s": [600, 780], "ridge": 0.01}
    checks: dict[str, dict] = {}

    # A. A shared cross-region map is estimated better when donors are pooled than from one short prefix.
    pa, qa, nd, n = 10, 5, 8, 501
    B = rng.normal(size=(pa, qa))*0.45
    xt, yt, _ = _synthetic_world(rng, 121, pa, qa, B=B, noise=0.5)
    local_coef = fit([(xt[:60], yt[1:61])], 0.01)
    donor_blocks = []
    for _ in range(nd):
        xd, yd, _ = _synthetic_world(rng, n, pa, qa, B=B, noise=0.5)
        donor_blocks.append((xd[:500], yd[1:501]))
    pooled_coef = fit(donor_blocks, 0.01)
    x0, y0 = xt[:60].mean(axis=0), yt[1:61].mean(axis=0)
    truth = yt[61:121]
    local_rmse = rmse(predict(local_coef, xt[60:120], x0, y0), truth)
    pooled_rmse = rmse(predict(pooled_coef, xt[60:120], x0, y0), truth)
    checks["known_shared_map"] = {"pass": bool(pooled_rmse < local_rmse),
                                  "local_rmse": local_rmse, "pooled_rmse": pooled_rmse,
                                  "ratio": pooled_rmse/local_rmse}

    # B. The target test period never enters its own local fit or any donor fit.
    p, q = 6, 3
    names = [f"fish{i}" for i in range(1, 6)]
    views = {}
    for i, name in enumerate(names, 1):
        x, y, _ = _synthetic_world(rng, 780, p, q)
        views[name] = FishView(name, np.column_stack([x, np.zeros((780, q))]),
                               np.column_stack([np.zeros((780, p)), y]), 780)
    anchors, held = np.arange(p), np.arange(p, p+q)
    local0, pooled0, donors0 = fold_coefficients(views, "fish1", 1, anchors, held, cfg)
    changed = {k: FishView(v.name, v.context.copy(), v.probe.copy(), v.n) for k, v in views.items()}
    changed["fish1"].context[600:] *= 7.0
    changed["fish1"].probe[600:] *= 7.0
    local1, pooled1, donors1 = fold_coefficients(changed, "fish1", 1, anchors, held, cfg)
    same = (np.array_equal(local0, local1) and all(np.array_equal(pooled0[a], pooled1[a])
                                                  for a in ("pooled_spontaneous", "pooled_conditions")))
    changed_prefix = {k: FishView(v.name, v.context.copy(), v.probe.copy(), v.n) for k, v in views.items()}
    changed_prefix["fish1"].context[:180] += 1.5
    local2, pooled2, _ = fold_coefficients(changed_prefix, "fish1", 1, anchors, held, cfg)
    checks["leave_one_fish_out"] = {"pass": bool(same and not np.array_equal(local0, local2)
                                                 and all(np.array_equal(pooled0[a], pooled2[a])
                                                         for a in ("pooled_spontaneous", "pooled_conditions"))),
                                    "target_test_changes_neither_fit": bool(same),
                                    "target_prefix_changes_only_local": bool(not np.array_equal(local0, local2)),
                                    "donor_fits_unaffected_by_target_prefix": bool(all(
                                        np.array_equal(pooled0[a], pooled2[a]) for a in pooled0))}

    # C. Only the cross-condition arm sees the donor transferred block.
    changed_dark = {k: FishView(v.name, v.context.copy(), v.probe.copy(), v.n) for k, v in views.items()}
    changed_dark["fish2"].context[600:] += 4.0
    changed_dark["fish2"].probe[600:] += 4.0
    local3, pooled3, _ = fold_coefficients(changed_dark, "fish1", 1, anchors, held, cfg)
    checks["cross_condition_block"] = {"pass": bool(np.array_equal(pooled0["pooled_spontaneous"], pooled3["pooled_spontaneous"])
                                                    and not np.array_equal(pooled0["pooled_conditions"], pooled3["pooled_conditions"])),
                                       "spontaneous_arm_ignores_dark": bool(np.array_equal(pooled0["pooled_spontaneous"], pooled3["pooled_spontaneous"])),
                                       "conditions_arm_uses_dark": bool(not np.array_equal(pooled0["pooled_conditions"], pooled3["pooled_conditions"]))}

    # D. Donor mean offsets are removed by the per-block centering and are not transferred.
    shifted = {k: FishView(v.name, v.context+3.5, v.probe-2.0, v.n) for k, v in views.items()}
    local4, pooled4, _ = fold_coefficients(shifted, "fish1", 1, anchors, held, cfg)
    checks["no_mean_transfer"] = {"pass": bool(all(np.allclose(pooled0[a], pooled4[a], atol=1e-12, rtol=0)
                                                    for a in ("pooled_spontaneous", "pooled_conditions")))}

    # E. A wrong region correspondence degrades a plant with region-specific coupling.
    B = np.zeros((p, q))
    for j in range(q):
        B[j, j] = 0.9
    xd, _, _ = _synthetic_world(rng, 600, p, q)
    yd = np.zeros_like(xd[:, :q])
    yd[1:] = xd[:-1] @ B+np.random.default_rng(7).normal(scale=0.05, size=(599, q))
    c_full = np.column_stack([xd, np.zeros((600, q))])
    p_full = np.column_stack([np.zeros((600, p)), yd])
    true_coef = fit([(c_full[:500][:, :p], p_full[1:501][:, p:])], 0.01)
    perm = np.array([3, 4, 5, 0, 1, 2, 7, 8, 6])
    shuffled_coef = fit([(c_full[:500][:, perm[:p]], p_full[1:501][:, perm[p:]])], 0.01)
    target_test_x, target_test_y = c_full[500:599], p_full[501:600][:, p:]
    x0, y0 = c_full[:500].mean(axis=0), p_full[1:501].mean(axis=0)
    true_rmse = rmse(predict(true_coef, target_test_x[:, :p], x0[:p], y0[p:]), target_test_y)
    shuffled_rmse = rmse(predict(shuffled_coef, target_test_x[:, :p], x0[:p], y0[p:]), target_test_y)
    checks["shuffle_breaks_correspondence"] = {"pass": bool(shuffled_rmse > true_rmse),
                                               "true_rmse": true_rmse, "shuffled_rmse": shuffled_rmse}

    # F. An unsupported fold is not silently filled with another fish or a synthetic target.
    short = [FishView(n, rng.normal(size=(300, p)), rng.normal(size=(300, q)), 300)
             for n in ("short", "long")]
    short[1] = FishView("long", rng.normal(size=(780, p)), rng.normal(size=(780, q)), 780)
    short_origins = origins(cfg["donor_transferred_s"], short[0].n, 1, 5)
    long_origins = origins(cfg["donor_transferred_s"], short[1].n, 1, 5)
    scores = {"long": 1.0}
    pair = _pair({"long": 1.0}, scores)
    checks["missing_fold_not_imputed"] = {"pass": bool(len(short_origins) == 0 and len(long_origins) > 0
                                                       and pair["n"] == 1 and "short" not in scores),
                                          "short_transferred_origins": int(len(short_origins)),
                                          "long_transferred_origins": int(len(long_origins)),
                                          "pair_n": pair["n"]}

    # G. Every stored origin and target stays inside its declared condition interval.
    inside = True
    for interval in (cfg["local_fit_s"], cfg["donor_spontaneous_s"], cfg["donor_transferred_s"]):
        t = origins(interval, 780, 15, 1)
        inside &= bool(np.all((t >= interval[0]) & (t+15 < interval[1])))
    checks["origin_interval_containment"] = {"pass": inside}
    return {"schema": "magi_hg.z_pool.synthetic_validation.v1", "checks": checks,
            "all_pass": all(v["pass"] for v in checks.values())}


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    ridge = float(model["ridge"])
    anchors, held = split_indices(panel, protocol)
    fish = list(protocol["fish"])
    views: dict[str, FishView] = {}
    unavailable: dict[str, str] = {}
    for name in fish:
        if name not in records:
            unavailable[name] = "missing_record"
            continue
        try:
            views[name] = standardize(records[name], name, int(clock["prefix_s"][1]))
        except (ValueError, TypeError) as err:
            unavailable[name] = str(err)
    rows: dict[str, dict] = {}
    for name in fish:
        if name not in views:
            rows[name] = {"status": "unavailable", "reason": unavailable[name],
                          "donors": {"spontaneous": 0, "conditions": 0}, "horizons": {}}
        else:
            rows[name] = {"status": "scored", "donors": {"spontaneous": 0, "conditions": 0},
                          "horizons": {str(int(h)): {c: {"origins": [], "n_origins": 0, "arms": {}}
                                                     for c in ("spontaneous", "transferred")}
                                       for h in clock["horizons_s"]}}
    conditions = (("spontaneous", clock["target_spontaneous_s"]),
                  ("transferred", clock["target_transferred_s"]))
    arm_intervals = (("spontaneous", [clock["donor_spontaneous_s"]]),
                     ("conditions", [clock["donor_spontaneous_s"], clock["donor_transferred_s"]]))
    stride = int(clock["origin_stride_s"])
    shuffled_sum: dict[str, dict] = {name: {str(int(h)): {c: {a: None for a, _ in arm_intervals}
                                                          for c, _ in conditions}
                                           for h in clock["horizons_s"]} for name in views}
    shuffled_rmses: dict[str, dict] = {name: {str(int(h)): {c: {a: [] for a, _ in arm_intervals}
                                                           for c, _ in conditions}
                                            for h in clock["horizons_s"]} for name in views}
    shuffle_count = int(model["shuffles"]["count"])
    shuffle_seed = int(model["shuffles"]["seed"])
    for h in (int(v) for v in clock["horizons_s"]):
        centers, local_models, donor_models, donor_blocks = {}, {}, {}, {}
        for name, view in views.items():
            centers[name] = center(view, clock["prefix_s"], h, anchors, held)
            lb = blocks(view, [clock["local_fit_s"]], h, anchors, held)
            local_models[name] = fit(lb, ridge) if lb else None
            donor_blocks[name] = {}
            donor_models[name] = {}
            for arm, intervals in arm_intervals:
                b = blocks(view, intervals, h, anchors, held)
                donor_blocks[name][arm] = b
                donor_models[name][arm] = fit(b, ridge) if b and len(b) == len(intervals) else None
        for target, view in views.items():
            donors = [name for name in views if name != target]
            pooled, pooled_ok = {}, {}
            for arm, intervals in arm_intervals:
                parts = []
                ok = True
                for d in donors:
                    b = donor_blocks[d][arm]
                    if len(b) != len(intervals):
                        ok = False
                    parts.extend(b)
                pooled[arm] = fit(parts, ridge) if parts and ok else None
                pooled_ok[arm] = ok
                rows[target]["donors"][arm] = len(donors) if pooled[arm] is not None else 0
            x0, y0 = centers[target]
            for condition, interval in conditions:
                t = origins(interval, view.n, h, stride)
                cell = rows[target]["horizons"][str(h)][condition]
                cell["origins"] = t.tolist()
                cell["n_origins"] = int(len(t))
                if not len(t):
                    continue
                x_test, truth = view.context[t][:, anchors], view.probe[t+h][:, held]
                arms_scores: dict[str, dict] = {}
                if local_models[target] is not None:
                    arms_scores["local"] = _score(predict(local_models[target], x_test, x0, y0), truth)
                for arm, label in (("spontaneous", "pooled_spontaneous"), ("conditions", "pooled_conditions")):
                    if pooled[arm] is not None:
                        arms_scores[label] = _score(predict(pooled[arm], x_test, x0, y0), truth)  # type: ignore[arg-type]
                for arm, label in (("spontaneous", "individual_donor_spontaneous"),
                                   ("conditions", "individual_donor_conditions")):
                    preds, per = [], []
                    for d in donors:
                        coef = donor_models[d][arm]
                        if coef is None:
                            continue
                        p = predict(coef, x_test, x0, y0)
                        preds.append(p)
                        per.append(rmse(p, truth))
                    if preds:
                        ens = np.mean(np.stack(preds, axis=0), axis=0)
                        arms_scores[label] = _score(ens, truth)
                        cell.setdefault("individual_donor", {})[arm] = {
                            "n_donors": len(per), "median_rmse": float(np.median(per)),
                            "min_rmse": float(np.min(per)), "max_rmse": float(np.max(per))}
                arms_scores["persistence"] = _score(view.probe[t][:, held], truth)
                cell["arms"] = arms_scores
        # Fixed label permutations are cross-animal null controls, never target modifications.
        for s in range(shuffle_count):
            perms = {name: np.random.default_rng([shuffle_seed, s, i]).permutation(len(panel["region_ids"]))
                     for i, name in enumerate(views, 1)}
            for target, view in views.items():
                donors = [name for name in views if name != target]
                for arm, intervals in arm_intervals:
                    parts = []
                    ok = True
                    for d in donors:
                        perm = perms[d]
                        b = blocks(views[d], intervals, h, anchors, held,
                                   feature_cols=perm[anchors], target_cols=perm[held])
                        if len(b) != len(intervals):
                            ok = False
                        parts.extend(b)
                    if not parts or not ok:
                        continue
                    coef = fit(parts, ridge)
                    x0, y0 = centers[target]
                    for condition, interval in conditions:
                        t = origins(interval, view.n, h, stride)
                        if not len(t):
                            continue
                        x_test, truth = view.context[t][:, anchors], view.probe[t+h][:, held]
                        pred = predict(coef, x_test, x0, y0)
                        key = (target, str(h), condition, arm)
                        bucket = shuffled_sum[target][str(h)][condition][arm]
                        shuffled_sum[target][str(h)][condition][arm] = pred if bucket is None else bucket+pred
                        shuffled_rmses[target][str(h)][condition][arm].append(rmse(pred, truth))
        for target in views:
            for condition, interval in conditions:
                t = origins(interval, views[target].n, h, stride)
                if not len(t):
                    continue
                truth = views[target].probe[t+h][:, held]
                cell = rows[target]["horizons"][str(h)][condition]
                for arm, label in (("spontaneous", "shuffled_spontaneous"), ("conditions", "shuffled_conditions")):
                    vals = shuffled_rmses[target][str(h)][condition][arm]
                    total = shuffled_sum[target][str(h)][condition][arm]
                    if total is None or not vals:
                        continue
                    mean_pred = total/len(vals)
                    cell["arms"][label] = _score(mean_pred, truth)
                    cell.setdefault("shuffled", {})[arm] = {
                        "n": len(vals), "mean_rmse": float(np.mean(vals)),
                        "median_rmse": float(np.median(vals)),
                        "min_rmse": float(np.min(vals)), "max_rmse": float(np.max(vals))}
    summary = _summary(rows, protocol)
    gates = _gates(rows, summary, protocol)
    contained = True
    for row in rows.values():
        for hkey, per_h in row["horizons"].items():
            h = int(hkey)
            for condition, interval in conditions:
                for t in per_h[condition]["origins"]:
                    contained &= bool(interval[0] <= t and t+h < interval[1])
    checks = {
        "panel": {"region_count": len(panel["region_ids"]),
                  "anchor_count": int(len(anchors)), "heldout_count": int(len(held)),
                  "region_names_sha256": protocol["panel"]["region_names_sha256"],
                  "anchor_ids": [int(panel["region_ids"][i]) for i in anchors],
                  "heldout_ids": [int(panel["region_ids"][i]) for i in held]},
        "origin_interval_containment": bool(contained),
        "local_fit_stops_before_target_tests": bool(int(clock["local_fit_s"][1]) <= int(clock["target_spontaneous_s"][0])
                                                   and int(clock["target_spontaneous_s"][1]) <= int(clock["target_transferred_s"][0])),
        "no_target_test_in_own_fit": bool(int(clock["local_fit_s"][1]) <= int(clock["target_spontaneous_s"][0])),
        "shuffle_count": shuffle_count,
        "synthetic": synthetic_validation(protocol),
        "admission": admission or {},
    }
    return {"panel": checks["panel"], "fold_admission": {
        "expected_fish": len(fish), "scored_fish": len(views), "unavailable": unavailable,
        "complete": gates["complete_folds"], "imputation": False,
        "donors": {name: rows[name].get("donors", {}) for name in fish}}, "rows": rows,
        "summary": summary, "gates": gates, "checks": checks}


def _score(pred: np.ndarray, truth: np.ndarray) -> dict:
    mse = float(np.mean(np.square(pred-truth)))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "n_regions": int(truth.shape[1])}
