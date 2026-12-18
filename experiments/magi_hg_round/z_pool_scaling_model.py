"""Equal-donor-second budget scaling for the frozen 22-fish Z-Pool cohort.

The lane asks a narrow question: at a fixed total of 600 donor-seconds, does a
pooled direct-horizon forecast improve with more donors seen for less time, or
with fewer donors seen for longer?  All candidate models are fit on donor
spontaneous prefixes ``[0, T)``; every target model uses only target prefixes.
Per-draw RMSEs are averaged within a fish; predictions are never averaged.

No network, no new animals, no stimulus verification: the transferred condition
is only the archived half-open interval ``[600, 780)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class FishView:
    name: str
    context: np.ndarray
    probe: np.ndarray
    n: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {name}")


def standardize(record, name: str, prefix_stop: int, tol: float = 1e-9) -> FishView:
    """Per-fish, per-region scaling on a fixed prefix, never a later sample."""
    c = np.asarray(record.context_target, dtype=np.float64)
    p = np.asarray(record.probe_target, dtype=np.float64)
    _require(c.ndim == 2 and p.shape == c.shape, "unsupported regional view shape")
    _require(c.shape[0] > prefix_stop > 0, "scaling prefix must leave a later sample")
    _finite("context", c)
    _finite("probe", p)
    cm, cs = c[:prefix_stop].mean(axis=0), c[:prefix_stop].std(axis=0)
    pm, ps = p[:prefix_stop].mean(axis=0), p[:prefix_stop].std(axis=0)
    _require(bool((cs >= tol).all()) and bool((ps >= tol).all()),
             "constant regional signal cannot be standardized")
    return FishView(name, (c-cm)/cs, (p-pm)/ps, int(c.shape[0]))


def origins(interval: Iterable[int], n: int, h: int, stride: int) -> np.ndarray:
    """Origins whose complete ``t -> t+h`` pair lies in the half-open interval."""
    lo, hi = (int(v) for v in interval)
    _require(lo >= 0 and hi > lo and h >= 0 and stride >= 1, "invalid origin interval")
    stop = min(hi, int(n))
    if stop-lo <= h:
        return np.empty(0, dtype=np.int64)
    return np.arange(lo, stop-h, stride, dtype=np.int64)


def split_indices(panel: dict, protocol: dict) -> tuple[np.ndarray, np.ndarray]:
    """Validate the fresh 57-region panel against the frozen 38/19 split."""
    ids = [int(v) for v in panel["region_ids"]]
    expected = [int(v) for v in protocol["panel"]["region_ids"]]
    _require(ids == expected, "fresh Z-map panel differs from the frozen 57-region panel")
    anchors = [i for i, r in enumerate(ids) if r in set(protocol["panel"]["anchor_ids"])]
    held = [i for i, r in enumerate(ids) if r in set(protocol["panel"]["heldout_ids"])]
    _require((len(anchors), len(held)) == (len(protocol["panel"]["anchor_ids"]),
                                           len(protocol["panel"]["heldout_ids"])),
             "fresh panel split does not match the frozen 38/19 scope")
    _require(not (set(anchors) & set(held)) and sorted(anchors+held) == list(range(len(ids))),
             "panel split is not a disjoint cover")
    names_sha = sha256(json.dumps(panel["names"], ensure_ascii=False,
                                  separators=(",", ":")).encode()).hexdigest()
    _require(names_sha == protocol["panel"]["region_names_sha256"],
             "fresh Z-map region names differ from the frozen panel")
    return np.asarray(anchors), np.asarray(held)


def pair_block(view: FishView, interval: Iterable[int], h: int, anchors: np.ndarray,
               held: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Feature/target rows whose source and target both stay in the interval."""
    t = origins(interval, view.n, h, 1)
    if not len(t):
        return None
    return view.context[t][:, anchors], view.probe[t+h][:, held]


def fit(blocks: Iterable[tuple[np.ndarray, np.ndarray]], ridge: float) -> np.ndarray:
    """Fixed-effects ridge; each block is centered on its own pair means."""
    parts = list(blocks)
    _require(bool(parts), "no training block")
    _require(ridge > 0 and np.isfinite(ridge), "invalid ridge")
    p, q = parts[0][0].shape[1], parts[0][1].shape[1]
    n = 0
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros((p, q), dtype=np.float64)
    for x, y in parts:
        _require(x.ndim == 2 and x.shape[1] == p and y.ndim == 2 and y.shape[1] == q
                 and len(x) == len(y) and len(x) > 0, "incompatible training block")
        _finite("training block", x)
        _finite("training block", y)
        xc, yc = x-x.mean(axis=0), y-y.mean(axis=0)
        xtx += xc.T @ xc
        xty += xc.T @ yc
        n += len(x)
    return np.linalg.solve(xtx+ridge*n*np.eye(p), xty)


def adapt(base: np.ndarray, blocks: Iterable[tuple[np.ndarray, np.ndarray]],
          penalty: float) -> tuple[np.ndarray, np.ndarray]:
    """Hierarchical adaptation ``B_pop + delta`` with a fixed penalty on delta."""
    parts = list(blocks)
    _require(bool(parts), "no target adaptation block")
    _require(penalty > 0 and np.isfinite(penalty), "invalid adaptation penalty")
    _require(base.ndim == 2 and np.isfinite(base).all(), "invalid pooled base")
    p, q = base.shape
    n = 0
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros((p, q), dtype=np.float64)
    for x, y in parts:
        _require(x.ndim == 2 and x.shape[1] == p and y.ndim == 2 and y.shape[1] == q
                 and len(x) == len(y) and len(x) > 0, "incompatible adaptation block")
        _finite("adaptation block", x)
        _finite("adaptation block", y)
        xc, yc = x-x.mean(axis=0), y-y.mean(axis=0)
        xtx += xc.T @ xc
        xty += xc.T @ yc
        n += len(x)
    rhs = xty-xtx @ base
    delta = np.linalg.solve(xtx+penalty*n*np.eye(p), rhs)
    return base+delta, delta


def center_pairs(view: FishView, interval: Iterable[int], h: int, anchors: np.ndarray,
                 held: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Prediction centers from a prefix; only complete pairs inside it are read."""
    block = pair_block(view, interval, h, anchors, held)
    _require(block is not None, "no calibration block")
    x, y = block
    return x.mean(axis=0), y.mean(axis=0), int(len(x))


def predict(coef: np.ndarray, x: np.ndarray, x_center: np.ndarray,
            y_center: np.ndarray) -> np.ndarray:
    return y_center+(x-x_center) @ coef


def score_prediction(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    _require(pred.shape == truth.shape, "prediction shape differs from truth")
    _finite("prediction", pred)
    _finite("truth", truth)
    mse = float(np.mean(np.square(pred-truth)))
    return mse, float(np.sqrt(mse))


def fish_index(name: str) -> int:
    _require(name.startswith("fish") and name[4:].isdigit(), f"unexpected fish name: {name}")
    return int(name[4:])


def donor_order(fish: Sequence[str], target: str, seed: int) -> tuple[str, ...]:
    """Seeded global donor order with the target removed; independent of outcomes."""
    _require(target in fish, "target is not in the frozen roster")
    _require(isinstance(seed, int) and seed >= 0, "invalid donor-order seed")
    global_order = sorted(fish, key=lambda name: sha256(f"{seed}:{name}".encode()).digest())
    donors = tuple(name for name in global_order if name != target)
    _require(len(donors) == len(fish)-1 and len(set(donors)) == len(donors),
             "duplicate donor roster")
    return donors


def draw_windows(order: Sequence[str], donors: int, draws: int) -> list[tuple[str, ...]]:
    """Nested cyclic windows: each donor is used ``donors`` times in ``draws``."""
    n = len(order)
    _require(1 <= donors <= n, "donor count exceeds the donor roster")
    _require(draws > 0 and draws % n == 0, "draws must balance every donor exactly")
    return [tuple(order[(r+j) % n] for j in range(donors)) for r in range(draws)]


def allocation_specs(protocol: dict) -> list[dict]:
    """Main budget allocations with an exact 600 donor-seconds total."""
    total = int(protocol["budget"]["total_donor_seconds"])
    out = []
    for item in protocol["budget"]["allocations"]:
        donors, prefix = int(item["donors"]), int(item["prefix_s"])
        _require(donors >= 1 and prefix >= 1, "invalid budget allocation")
        _require(donors*prefix == total, "budget allocation does not spend the exact total")
        out.append({"label": str(item["label"]), "arm": str(item["arm"]),
                    "donors": donors, "prefix_s": prefix})
    _require(len({row["arm"] for row in out}) == len(out), "duplicate pooled arm")
    return out


def main_draws(protocol: dict, order: Sequence[str], h: int) -> list[dict]:
    """Draws for the four main allocations at one horizon."""
    draws = int(protocol["budget"]["draws"])
    specs = []
    for alloc in allocation_specs(protocol):
        k, prefix = alloc["donors"], alloc["prefix_s"]
        _require(prefix-h > 0, "donor prefix leaves no complete pair")
        pairs = (prefix-h,)*k
        specs.append({
            "label": alloc["label"], "arm": alloc["arm"], "kind": "donor_pooled",
            "donors": k, "prefix_s": (prefix,)*k, "pairs": pairs,
            "total_pairs": sum(pairs), "windows": draw_windows(order, k, draws),
        })
    return specs


def equal_pair_specs(protocol: dict, order: Sequence[str], h: int) -> list[dict]:
    """The h=15 equal-pair sensitivity: 450 pairs split as evenly as possible."""
    cfg = protocol["equal_pair_sensitivity"]
    if not bool(cfg.get("enabled", True)) or int(cfg["horizon_s"]) != int(h):
        return []
    total = int(cfg["total_pairs_per_draw"])
    draws = int(protocol["budget"]["draws"])
    specs = []
    for item in cfg["allocations"]:
        k = int(item["donors"])
        _require(k >= 1, "invalid equal-pair allocation")
        base, extra = divmod(total, k)
        pairs = tuple([base+1]*extra+[base]*(k-extra))
        _require(sum(pairs) == total, "equal-pair allocation does not sum to the total")
        _require(min(pairs) > 0, "equal-pair donor receives no pair")
        prefix = tuple(int(v)+int(h) for v in pairs)
        if "pairs_per_donor" in item:
            _require(tuple(int(v) for v in item["pairs_per_donor"]) == pairs,
                     "equal-pair protocol pairs differ from the balanced rule")
        if "prefix_s_per_donor" in item:
            _require(tuple(int(v) for v in item["prefix_s_per_donor"]) == prefix,
                     "equal-pair protocol prefixes differ from pairs + horizon")
        if "total_pairs" in item:
            _require(int(item["total_pairs"]) == total,
                     "equal-pair protocol total differs from the preregistered total")
        specs.append({
            "label": str(item["label"]), "arm": str(item["arm"]),
            "kind": "donor_pooled_equal_pairs", "donors": k,
            "prefix_s": prefix, "pairs": pairs, "total_pairs": sum(pairs),
            "windows": draw_windows(order, k, draws),
        })
    _require(len({row["arm"] for row in specs}) == len(specs), "duplicate equal-pair arm")
    return specs


def draw_manifest(specs: Iterable[dict]) -> dict:
    """Deterministic donor manifest and digest for one fish."""
    out = {}
    for spec in specs:
        payload = {"windows": [list(row) for row in spec["windows"]],
                   "prefix_s_per_position": list(spec["prefix_s"]),
                   "pairs_per_position": list(spec["pairs"])}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        out[spec["label"]] = {
            "arm": spec["arm"], "n_donors": spec["donors"],
            "windows": [list(row) for row in spec["windows"]],
            "prefix_s_per_position": list(spec["prefix_s"]),
            "pairs_per_position": list(spec["pairs"]),
            "total_pairs": int(spec["total_pairs"]),
            "sha256": sha256(encoded.encode()).hexdigest(),
        }
    return out


def aggregate_draws(rmses: Sequence[float], mses: Sequence[float] | None = None) -> dict:
    """Equal-weight loss aggregation; never an average of predictions."""
    r = np.asarray(list(rmses), dtype=np.float64)
    _require(len(r) > 0, "no draw loss to aggregate")
    _finite("draw RMSE", r)
    out = {"n_draws": int(r.size), "mean_rmse": float(r.mean()),
           "sd_rmse": float(r.std(ddof=0)), "min_rmse": float(r.min()),
           "max_rmse": float(r.max())}
    if mses is not None:
        m = np.asarray(list(mses), dtype=np.float64)
        _require(m.shape == r.shape, "draw MSE and RMSE counts differ")
        _finite("draw MSE", m)
        out["mean_mse"] = float(m.mean())
    return out


def _arm_value(row: dict, arm: str, condition: str, h: int, field: str = "mean_rmse") -> float | None:
    try:
        value = row["conditions"][condition]["horizons"][str(h)]["arms"][arm][field]
    except KeyError:
        return None
    if not np.isfinite(value):
        return None
    return float(value)


def pair_summary(rows: dict, candidate: str, reference: str, condition: str, h: int) -> dict:
    names = []
    for name, row in rows.items():
        c = _arm_value(row, candidate, condition, h)
        r = _arm_value(row, reference, condition, h)
        if c is not None and r is not None and r > 0:
            names.append(name)
    names.sort(key=fish_index)
    if not names:
        return {"candidate": candidate, "reference": reference, "n": 0,
                "wins": 0, "median_relative_gain": None,
                "mean_relative_gain": None, "fish_gains": {}}
    diffs = np.asarray([_arm_value(rows[n], reference, condition, h)
                        - _arm_value(rows[n], candidate, condition, h) for n in names])
    refs = np.asarray([_arm_value(rows[n], reference, condition, h) for n in names])
    rel = diffs/refs
    return {"candidate": candidate, "reference": reference, "n": len(names),
            "wins": int(np.count_nonzero(rel > 0)),
            "median_relative_gain": float(np.median(rel)),
            "mean_relative_gain": float(np.mean(rel)),
            "fish_gains": {name: float(value) for name, value in zip(names, rel, strict=True)}}


def _arm_summary(rows: dict, arm: str, condition: str, h: int) -> dict | None:
    values = [v for row in rows.values()
              if (v := _arm_value(row, arm, condition, h)) is not None]
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {"n_fish": int(arr.size), "mean_rmse": float(arr.mean()),
            "median_rmse": float(np.median(arr))}


def summary(rows: dict, protocol: dict) -> dict:
    out = {}
    for condition in ("spontaneous", "transferred"):
        out[condition] = {}
        for h in (int(v) for v in protocol["clock"]["horizons_s"]):
            present = sorted({arm for row in rows.values()
                              for arm in row.get("conditions", {}).get(condition, {})
                              .get("horizons", {}).get(str(h), {}).get("arms", {})})
            arms = {arm: stat for arm in present
                    if (stat := _arm_summary(rows, arm, condition, h)) is not None}
            pairs = {}
            for family in protocol["evaluation"]["pair_families"]:
                for candidate, reference in family["pairs"]:
                    if candidate in arms and reference in arms:
                        pairs[f"{candidate}_vs_{reference}"] = pair_summary(
                            rows, candidate, reference, condition, h)
            out[condition][str(h)] = {"arms": arms, "pairs": pairs}
    return out


def primary(rows: dict, summary_table: dict, protocol: dict) -> dict:
    cfg = protocol["evaluation"]["primary"]
    h = int(cfg["horizon_s"])
    condition = str(cfg["condition"])
    bucket = summary_table[condition][str(h)]
    comparisons = []
    for item in cfg["comparisons"]:
        candidate, reference = str(item["candidate"]), str(item["reference"])
        pair = bucket["pairs"].get(f"{candidate}_vs_{reference}")
        comparisons.append({"id": f"{candidate}_vs_{reference}", "candidate": candidate,
                            "reference": reference, "result": pair,
                            "available": pair is not None})
    equal = None
    if cfg.get("equal_pair_comparison"):
        candidate, reference = (str(v) for v in cfg["equal_pair_comparison"])
        pair = bucket["pairs"].get(f"{candidate}_vs_{reference}")
        equal = {"id": f"{candidate}_vs_{reference}", "candidate": candidate,
                 "reference": reference, "result": pair, "available": pair is not None}
    return {"condition": condition, "horizon_s": h, "comparisons": comparisons,
            "equal_pair_comparison": equal,
            "rule": "Equal-fish median relative gain and wins only; positive gain means the "
                    "candidate has lower RMSE. No p-values, no promotion, no significance claim."}


def _validate_protocol(protocol: dict) -> None:
    clock = protocol["clock"]
    horizons = [int(v) for v in clock["horizons_s"]]
    local = [int(v) for v in clock["local_budgets_s"]]
    scaling = [int(v) for v in clock["scaling_prefix_s"]]
    _require(horizons and max(horizons) > 0, "no positive horizon")
    _require(scaling[0] == 0 and scaling[1] > max(horizons), "scaling prefix too short")
    _require(local and min(local) >= scaling[1], "local budget shorter than the fixed scaling prefix")
    _require(max(local) < int(clock["target_spontaneous_s"][0]), "local fit reaches the test period")
    pooled_center = [int(v) for v in protocol["model"]["pooled_centering_prefix_s"]]
    _require(pooled_center[0] == 0 and pooled_center[1] > max(horizons)
             and pooled_center[1] <= int(clock["target_spontaneous_s"][0]),
             "pooled centering prefix must be a target prefix before the test period")
    _require(int(clock["target_spontaneous_s"][1]) <= int(clock["target_transferred_s"][0]),
             "target conditions overlap")
    _require(int(clock["origin_stride_s"]) >= 1, "invalid origin stride")
    _require(int(protocol["equal_pair_sensitivity"]["horizon_s"]) in horizons,
             "equal-pair horizon is not in the scored horizons")
    primary_cfg = protocol["evaluation"]["primary"]
    _require(int(primary_cfg["horizon_s"]) in horizons,
             "primary horizon is not in the scored horizons")
    _require(str(primary_cfg["condition"]) in ("spontaneous", "transferred"),
             "primary condition is not a declared condition")
    fish = list(protocol["fish"])
    _require(len(fish) == len(set(fish)), "duplicate fish roster")
    donors = len(fish)-1
    _require(isinstance(protocol["budget"].get("draw_seed"), int)
             and int(protocol["budget"]["draw_seed"]) >= 0,
             "draw_seed must be a nonnegative integer")
    _require(int(protocol["budget"]["draws"]) % donors == 0,
             "draw count does not balance every donor")
    specs = allocation_specs(protocol)
    acceptance = protocol["acceptance"]
    _require(int(acceptance["required_fish"]) == len(fish), "acceptance fish count differs from roster")
    _require(int(acceptance["required_donors"]) == donors, "acceptance donor count differs")
    _require(int(acceptance["required_draws"]) == int(protocol["budget"]["draws"]),
             "acceptance draw count differs from the budget design")
    _require([int(v) for v in acceptance["required_local_budgets_s"]] == local,
             "acceptance local budgets differ from the clock design")
    _require([str(v) for v in acceptance["required_allocations"]]
             == [spec["label"] for spec in specs],
             "acceptance allocations differ from the budget design")
    for spec in specs:
        _require(spec["prefix_s"] <= int(clock["donor_spontaneous_s"][1]),
                 "donor prefix exceeds the spontaneous donor interval")
        _require(spec["prefix_s"] - max(horizons) > 0, "donor prefix leaves no pair")
    for h in horizons:
        for spec in equal_pair_specs(protocol, tuple(fish[:donors]), h):
            _require(max(spec["prefix_s"]) <= int(clock["donor_spontaneous_s"][1]),
                     "equal-pair prefix exceeds the spontaneous donor interval")
    known = {spec["arm"] for spec in specs}
    known |= {f"local{int(v)}" for v in local}
    known |= {"persistence"}
    known |= {f"hier_{spec['arm'].removeprefix('pooled_')}_local{int(b)}"
              for spec in specs for b in local}
    eq_arms = {str(item["arm"]) for item in protocol["equal_pair_sensitivity"]["allocations"]}
    known |= eq_arms
    for family in protocol["evaluation"]["pair_families"]:
        for candidate, reference in family["pairs"]:
            _require(candidate in known and reference in known,
                     f"pair family references an unknown arm: {candidate}, {reference}")
    for item in protocol["evaluation"]["primary"]["comparisons"]:
        _require(str(item["candidate"]) in known and str(item["reference"]) in known,
                 "primary comparison references an unknown arm")
    if protocol["evaluation"]["primary"].get("equal_pair_comparison"):
        for arm in protocol["evaluation"]["primary"]["equal_pair_comparison"]:
            _require(str(arm) in known, "primary equal-pair comparison references an unknown arm")


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None) -> dict:
    _validate_protocol(protocol)
    clock, model, budget = protocol["clock"], protocol["model"], protocol["budget"]
    ridge = float(model["ridge"])
    penalty = float(model["hierarchical"]["delta_penalty"])
    seed = int(budget["draw_seed"])
    h_list = [int(v) for v in clock["horizons_s"]]
    local_budgets = [int(v) for v in clock["local_budgets_s"]]
    scaling = (int(clock["scaling_prefix_s"][0]), int(clock["scaling_prefix_s"][1]))
    pooled_center = (int(model["pooled_centering_prefix_s"][0]),
                     int(model["pooled_centering_prefix_s"][1]))
    stride = int(clock["origin_stride_s"])
    fish = list(protocol["fish"])
    conditions = (("spontaneous", tuple(int(v) for v in clock["target_spontaneous_s"])),
                  ("transferred", tuple(int(v) for v in clock["target_transferred_s"])))
    anchors, held = split_indices(panel, protocol)

    views: dict[str, FishView] = {}
    unavailable: dict[str, str] = {}
    scored_stop = int(clock["target_transferred_s"][1])
    for name in fish:
        if name not in records:
            unavailable[name] = "missing_record"
            continue
        try:
            view = standardize(records[name], name, scaling[1])
        except (ValueError, TypeError) as err:
            unavailable[name] = str(err)
            continue
        if view.n < scored_stop:
            unavailable[name] = "record_shorter_than_scored_intervals"
            continue
        if view.context.shape[1] != len(panel["region_ids"]):
            unavailable[name] = "regional_width_differs_from_panel"
            continue
        views[name] = view

    block_cache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray] | None] = {}

    def block(name: str, prefix: int, h: int) -> tuple[np.ndarray, np.ndarray] | None:
        key = (name, int(prefix), int(h))
        if key not in block_cache:
            block_cache[key] = pair_block(views[name], [0, int(prefix)], h, anchors, held)
        return block_cache[key]

    center_cache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, int]] = {}

    def centers(name: str, h: int, prefix: int) -> tuple[np.ndarray, np.ndarray]:
        key = (name, int(h), int(prefix))
        if key not in center_cache:
            center_cache[key] = center_pairs(views[name], [0, int(prefix)], int(h), anchors, held)
        x_center, y_center, count = center_cache[key]
        _require(count > 0, "empty prediction center")
        return x_center, y_center

    test_cache: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, view in views.items():
        for h in h_list:
            for condition, interval in conditions:
                t = origins(interval, view.n, h, stride)
                test_cache[(name, h, condition)] = (
                    t, view.context[t][:, anchors], view.probe[t+h][:, held])

    rows: dict[str, dict] = {}
    for name in fish:
        if name not in views:
            rows[name] = {"status": "unavailable", "reason": unavailable[name],
                          "conditions": {}}
        else:
            rows[name] = {"status": "scored", "conditions": {
                condition: {"horizons": {str(h): {"origins": test_cache[(name, h, condition)][0].tolist(),
                                                  "n_origins": int(len(test_cache[(name, h, condition)][0])),
                                                  "n_regions": int(len(held)),
                                                  "arms": {}} for h in h_list}}
                for condition, _ in conditions}, "draws": {}}

    per_draw: dict[str, dict[str, dict[str, list[tuple[float, float]]]]] = {name: {} for name in views}
    training: dict[str, dict[str, dict[str, dict]]] = {name: {} for name in views}
    failures: dict[str, dict[str, str]] = {name: {} for name in views}

    def record(name: str, arm: str, condition: str, h: int, score: tuple[float, float]) -> None:
        per_draw[name].setdefault(arm, {}).setdefault(str(h), {}).setdefault(condition, []).append(score)

    def note(name: str, arm: str, h: int, meta: dict) -> None:
        training[name].setdefault(arm, {})[str(h)] = meta

    def fail(name: str, arm: str, h: int, reason: str) -> None:
        failures[name][f"{arm}@{h}"] = reason

    for name, view in views.items():
        order = donor_order(fish, name, seed)
        missing_donors = tuple(donor for donor in order if donor not in views)
        donor_complete = not missing_donors
        manifest_h = max(h_list)
        eq_h = int(protocol["equal_pair_sensitivity"]["horizon_s"])
        if donor_complete:
            draws_main = {h: main_draws(protocol, order, h) for h in h_list}
            draws_equal = {h: equal_pair_specs(protocol, order, h) for h in h_list}
            rows[name]["draws"] = {
                "main": draw_manifest(main_draws(protocol, order, manifest_h)),
                "equal_pair": draw_manifest(equal_pair_specs(protocol, order, eq_h)),
                "manifest_note": "Main windows are horizon-independent; manifest pairs use "
                                 f"h={manifest_h}. Equal-pair manifest uses h={eq_h}.",
            }
        else:
            draws_main = {h: [] for h in h_list}
            draws_equal = {h: [] for h in h_list}
            rows[name]["draws"] = {"main": {}, "equal_pair": {},
                                   "missing_donors": list(missing_donors),
                                   "manifest_note": "Incomplete donor roster; donor-dependent "
                                                    "arms are unavailable, not imputed."}
            for h in h_list:
                for spec in allocation_specs(protocol):
                    fail(name, spec["arm"], h, "incomplete_donor_roster")
                    for b in local_budgets:
                        fail(name, f"hier_{spec['arm'].removeprefix('pooled_')}_local{int(b)}",
                             h, "incomplete_donor_roster")
                for spec in equal_pair_specs(protocol, order, h):
                    fail(name, spec["arm"], h, "incomplete_donor_roster")
        for h in h_list:
            for b in local_budgets:
                arm = f"local{int(b)}"
                part = block(name, b, h)
                if part is None:
                    fail(name, arm, h, "empty_target_prefix")
                    continue
                x_center, y_center = centers(name, h, b)
                coef = fit([part], ridge)
                note(name, arm, h, {"kind": "local_prefix", "prefix_s": int(b),
                                    "total_pairs": int(len(part[0])),
                                    "center_prefix_s": int(b)})
                for condition, _ in conditions:
                    _, xt, truth = test_cache[(name, h, condition)]
                    record(name, arm, condition, h, score_prediction(
                        predict(coef, xt, x_center, y_center), truth))
            for condition, _ in conditions:
                t, _, truth = test_cache[(name, h, condition)]
                record(name, "persistence", condition, h, score_prediction(
                    view.probe[t][:, held], truth))
            note(name, "persistence", h, {"kind": "persistence", "total_pairs": 0})
            if not donor_complete:
                continue
            pooled_x, pooled_y = centers(name, h, pooled_center[1])
            for spec in draws_main[h]:
                arm = spec["arm"]
                prefixes, pairs = spec["prefix_s"], spec["pairs"]
                for r, window in enumerate(spec["windows"]):
                    parts = []
                    ok = True
                    for donor, prefix in zip(window, prefixes, strict=True):
                        part = block(donor, prefix, h)
                        if part is None:
                            ok = False
                            break
                        parts.append(part)
                    if not ok:
                        fail(name, arm, h, f"empty_donor_prefix_draw{r}")
                        continue
                    coef = fit(parts, ridge)
                    note(name, arm, h, {"kind": "donor_pooled",
                                        "n_donors": spec["donors"],
                                        "prefix_s_per_donor": [int(v) for v in prefixes],
                                        "pairs_per_donor": [int(v) for v in pairs],
                                        "total_pairs": int(sum(pairs)),
                                        "center_prefix_s": pooled_center[1]})
                    for condition, _ in conditions:
                        _, xt, truth = test_cache[(name, h, condition)]
                        record(name, arm, condition, h, score_prediction(
                            predict(coef, xt, pooled_x, pooled_y), truth))
                    for b in local_budgets:
                        local_part = block(name, b, h)
                        hier_arm = f"hier_{arm.removeprefix('pooled_')}_local{int(b)}"
                        if local_part is None:
                            fail(name, hier_arm, h, "empty_target_prefix")
                            continue
                        adapted, _ = adapt(coef, [local_part], penalty)
                        hx, hy = centers(name, h, b)
                        note(name, hier_arm, h, {"kind": "hierarchical",
                                                 "base_arm": arm,
                                                 "n_donors": spec["donors"],
                                                 "donor_pairs": int(sum(pairs)),
                                                 "donor_pairs_per_donor": [int(v) for v in pairs],
                                                 "local_prefix_s": int(b),
                                                 "local_pairs": int(len(local_part[0])),
                                                 "total_pairs": int(sum(pairs)+len(local_part[0])),
                                                 "center_prefix_s": int(b)})
                        for condition, _ in conditions:
                            _, xt, truth = test_cache[(name, h, condition)]
                            record(name, hier_arm, condition, h, score_prediction(
                                predict(adapted, xt, hx, hy), truth))
            for spec in draws_equal[h]:
                arm = spec["arm"]
                prefixes, pairs = spec["prefix_s"], spec["pairs"]
                for r, window in enumerate(spec["windows"]):
                    parts = []
                    ok = True
                    for donor, prefix in zip(window, prefixes, strict=True):
                        part = block(donor, prefix, h)
                        if part is None:
                            ok = False
                            break
                        parts.append(part)
                    if not ok:
                        fail(name, arm, h, f"empty_donor_prefix_draw{r}")
                        continue
                    coef = fit(parts, ridge)
                    note(name, arm, h, {"kind": "donor_pooled_equal_pairs",
                                        "n_donors": spec["donors"],
                                        "prefix_s_per_donor": [int(v) for v in prefixes],
                                        "pairs_per_donor": [int(v) for v in pairs],
                                        "total_pairs": int(sum(pairs)),
                                        "center_prefix_s": pooled_center[1]})
                    for condition, _ in conditions:
                        _, xt, truth = test_cache[(name, h, condition)]
                        record(name, arm, condition, h, score_prediction(
                            predict(coef, xt, pooled_x, pooled_y), truth))

    # Arm aggregation: equal-weight per-draw losses within each fish.
    for name in views:
        expected = {"pooled": int(budget["draws"]), "equal": int(budget["draws"])}
        for arm, by_h in per_draw[name].items():
            for hkey, by_condition in by_h.items():
                h = int(hkey)
                expected_draws = 1 if (arm == "persistence" or arm.startswith("local")) else expected[
                    "equal" if arm.startswith("pooled_eq") else "pooled"]
                for condition, condition_draws in by_condition.items():
                    key = f"{arm}@{h}"
                    if key in failures[name]:
                        continue
                    if len(condition_draws) != expected_draws:
                        fail(name, arm, h, f"draw_count_{len(condition_draws)}")
                        continue
                    rmses = [score[1] for score in condition_draws]
                    mses = [score[0] for score in condition_draws]
                    aggregate = aggregate_draws(rmses, mses)
                    meta = training[name].get(arm, {}).get(str(h), {})
                    rows[name]["conditions"][condition]["horizons"][str(h)]["arms"][arm] = {
                        **aggregate, "training": meta}
        for key, reason in failures[name].items():
            arm, htext = key.rsplit("@", 1)
            for condition, _ in conditions:
                cell = rows[name]["conditions"][condition]["horizons"][htext]
                cell["arms"].setdefault(arm, {"available": False, "reason": reason})

    summary_table = summary(rows, protocol)
    primary_table = primary(rows, summary_table, protocol)

    contained = True
    for row in rows.values():
        for condition, interval in conditions:
            for h in h_list:
                cell = row["conditions"].get(condition, {}).get("horizons", {}).get(str(h))
                if cell is None:
                    continue
                for t in cell["origins"]:
                    contained &= bool(interval[0] <= t and t+int(h) < interval[1])
    prefix_contained = True
    target_contained = True
    center_contained = True
    for name, by_arm in training.items():
        for arm, by_h in by_arm.items():
            for h, meta in by_h.items():
                if meta.get("kind") in ("donor_pooled", "donor_pooled_equal_pairs"):
                    prefix_contained &= all(
                        int(pair) == int(prefix)-int(h) and int(prefix) > int(h)
                        for prefix, pair in zip(meta["prefix_s_per_donor"],
                                                meta["pairs_per_donor"], strict=True))
                    prefix_contained &= sum(meta["pairs_per_donor"]) == meta["total_pairs"]
                    center_contained &= int(meta["center_prefix_s"]) == pooled_center[1]
                elif meta.get("kind") == "local_prefix":
                    target_contained &= int(meta["total_pairs"]) == int(meta["prefix_s"])-int(h)
                    center_contained &= int(meta["center_prefix_s"]) == int(meta["prefix_s"])
                elif meta.get("kind") == "hierarchical":
                    target_contained &= int(meta["local_pairs"]) == int(meta["local_prefix_s"])-int(h)
                    target_contained &= int(meta["donor_pairs"]) == sum(meta["donor_pairs_per_donor"])
                    center_contained &= int(meta["center_prefix_s"]) == int(meta["local_prefix_s"])
    donor_exclusion = True
    for name, row in rows.items():
        if row["status"] != "scored":
            continue
        for label, manifest in row["draws"]["main"].items():
            if manifest["n_donors"] >= len(fish):
                continue
            for window in manifest["windows"]:
                donor_exclusion &= name not in window
        for label, manifest in row["draws"]["equal_pair"].items():
            for window in manifest["windows"]:
                donor_exclusion &= name not in window
    balanced = True
    for name in views:
        order = donor_order(fish, name, seed)
        for spec in allocation_specs(protocol):
            windows = draw_windows(order, spec["donors"], int(budget["draws"]))
            counts = {donor: 0 for donor in order}
            for window in windows:
                for donor in window:
                    counts[donor] += 1
            balanced &= all(count == spec["donors"] for count in counts.values())
            balanced &= len({tuple(window) for window in windows}) == len(windows)
        for h in h_list:
            for spec in equal_pair_specs(protocol, order, h):
                windows = draw_windows(order, spec["donors"], int(budget["draws"]))
                counts = {donor: 0 for donor in order}
                for window in windows:
                    for donor in window:
                        counts[donor] += 1
                balanced &= all(count == spec["donors"] for count in counts.values())
    exact_pairs = bool(all(sum(spec["pairs"]) == int(protocol["equal_pair_sensitivity"]["total_pairs_per_draw"])
                           for h in h_list for spec in equal_pair_specs(protocol, donor_order(fish, fish[0], seed), h)))
    exact_seconds = all(spec["donors"]*spec["prefix_s"] == int(budget["total_donor_seconds"])
                        for spec in allocation_specs(protocol))
    equal_matches = True
    if any(int(protocol["equal_pair_sensitivity"]["horizon_s"]) == h for h in h_list):
        h = int(protocol["equal_pair_sensitivity"]["horizon_s"])
        for name, row in rows.items():
            if row["status"] != "scored":
                continue
            for condition, _ in conditions:
                cell = row["conditions"][condition]["horizons"][str(h)]["arms"]
                if "pooled_d10" in cell and "pooled_eq450_d10" in cell:
                    equal_matches &= bool(np.isclose(cell["pooled_d10"]["mean_rmse"],
                                                      cell["pooled_eq450_d10"]["mean_rmse"],
                                                      rtol=0, atol=1e-12))
    checks = {
        "panel": {"region_count": len(panel["region_ids"]),
                  "anchor_count": int(len(anchors)), "heldout_count": int(len(held)),
                  "region_names_sha256": protocol["panel"]["region_names_sha256"],
                  "anchor_ids": [int(panel["region_ids"][i]) for i in anchors],
                  "heldout_ids": [int(panel["region_ids"][i]) for i in held]},
        "origin_interval_containment": bool(contained),
        "training_prefix_containment": bool(prefix_contained),
        "target_training_prefix_containment": bool(target_contained),
        "center_prefix_containment": bool(center_contained),
        "pooled_centering_prefix_s": pooled_center[1],
        "fixed_scaling_prefix_s": scaling[1],
        "min_local_budget_s": min(local_budgets),
        "local_fit_stops_before_target_tests": bool(max(local_budgets) < int(clock["target_spontaneous_s"][0])),
        "donors_exclude_target": bool(donor_exclusion),
        "draws_balanced_each_donor_used_equally": bool(balanced),
        "main_budgets_exact_donor_seconds": bool(exact_seconds),
        "equal_pair_total_exact": bool(exact_pairs),
        "equal_pair_d10_matches_main_d10": bool(equal_matches),
        "equal_pair_d10_check_applicable": bool(any(
            "pooled_eq450_d10" in row["conditions"].get(condition, {})
            .get("horizons", {}).get(str(int(protocol["equal_pair_sensitivity"]["horizon_s"])), {})
            .get("arms", {})
            for row in rows.values() for condition in ("spontaneous", "transferred"))),
        "no_imputation": True,
        "synthetic": synthetic_validation(protocol),
        "admission": admission or {},
    }
    design = {
        "scaling_prefix_s": list(scaling),
        "local_budgets_s": local_budgets,
        "horizons_s": h_list,
        "main_allocations": [
            {"arm": spec["arm"], "n_donors": spec["donors"], "prefix_s": spec["prefix_s"],
             "total_donor_seconds": spec["donors"]*spec["prefix_s"],
             "pairs_by_horizon": {str(h): spec["donors"]*(spec["prefix_s"]-h) for h in h_list}}
            for spec in allocation_specs(protocol)],
        "equal_pair_allocations": [
            {"arm": spec["arm"], "n_donors": spec["donors"],
             "pairs_per_donor": list(spec["pairs"]),
             "prefix_s_per_donor": list(spec["prefix_s"]),
             "total_pairs": spec["total_pairs"]}
            for spec in equal_pair_specs(protocol, donor_order(fish, fish[0], seed),
                                         int(protocol["equal_pair_sensitivity"]["horizon_s"]))],
        "draws_per_target_allocation": int(budget["draws"]),
        "deterministic_arms": [f"local{int(v)}" for v in local_budgets]+["persistence"],
        "draw_dependent_arms": [spec["arm"] for spec in allocation_specs(protocol)]
                               +[f"hier_{spec['arm'].removeprefix('pooled_')}_local{int(b)}"
                                 for spec in allocation_specs(protocol) for b in local_budgets]
                               +[str(item["arm"]) for item in
                                 protocol["equal_pair_sensitivity"]["allocations"]],
        "loss_aggregation": "Per-draw RMSE over all scored origin-region entries; fish arm value "
                            "is the equal-weight mean of its draw RMSEs, never a mean prediction.",
        "prediction_centering": "Pooled and equal-pair arms use target pair centers on "
                                f"[0,{pooled_center[1]}) s; each local or hierarchical arm uses its own "
                                "[0,b) target pair centers. Centers read only complete t,t+h pairs inside "
                                "that prefix. Scaling stays fixed at the [0,60) prefix, so all errors share "
                                "one z unit across local budgets.",
        "conditions": {"spontaneous": list(conditions[0][1]),
                       "transferred": list(conditions[1][1]),
                       "transferred_note": "Archived half-open interval only; not a verified stimulus."},
    }
    failure_records = {name: dict(reasons) for name, reasons in failures.items() if reasons}
    return {
        "design": design,
        "fold_admission": {
            "expected_fish": len(fish), "scored_fish": len(views),
            "unavailable": unavailable,
            "complete": bool(len(views) == int(protocol["acceptance"]["required_fish"])
                             and not failure_records),
            "arm_failures": failure_records,
            "imputation": False,
            "donors": {name: sum(donor in views for donor in donor_order(fish, name, seed))
                       for name in views},
            "required_donors": int(protocol["acceptance"]["required_donors"]),
            "draws": int(budget["draws"]),
        },
        "rows": rows, "summary": summary_table, "primary": primary_table,
        "checks": checks,
    }


def synthetic_validation(protocol: dict) -> dict:
    """Deterministic edge checks; uses no archived signal."""
    checks: dict[str, dict] = {}
    fish = list(protocol["fish"])
    target = fish[0]
    seed = int(protocol["budget"]["draw_seed"])
    order = donor_order(fish, target, seed)
    draws = int(protocol["budget"]["draws"])
    hmax = max(int(v) for v in protocol["clock"]["horizons_s"])

    # A. Cyclic windows are nested, balanced and never contain the target.
    nesting = True
    for spec in allocation_specs(protocol):
        windows = draw_windows(order, spec["donors"], draws)
        nesting &= len({tuple(w) for w in windows}) == len(windows)
        counts = {donor: 0 for donor in order}
        for window in windows:
            nesting &= target not in window and len(set(window)) == len(window)
            for donor in window:
                counts[donor] += 1
        nesting &= all(count == spec["donors"] for count in counts.values())
    windows_by_k = {spec["donors"]: draw_windows(order, spec["donors"], draws)
                    for spec in allocation_specs(protocol)}
    for r in range(draws):
        prior: set[str] = set()
        for k in sorted(windows_by_k):
            current = set(windows_by_k[k][r])
            nesting &= prior <= current
            prior = current
    checks["draws_nested_balanced_no_target"] = {"pass": bool(nesting),
                                                 "draws": draws, "donors": len(order)}

    # B. Equal-pair sensitivity spends exactly 450 pairs, balanced as possible.
    eq_h = int(protocol["equal_pair_sensitivity"]["horizon_s"])
    eq_specs = equal_pair_specs(protocol, order, eq_h)
    total = int(protocol["equal_pair_sensitivity"]["total_pairs_per_draw"])
    eq_ok = bool(eq_specs) and all(spec["total_pairs"] == total for spec in eq_specs)
    four = next((spec for spec in eq_specs if spec["donors"] == 4), None)
    if four is not None:
        eq_ok &= max(four["pairs"])-min(four["pairs"]) <= 1
        eq_ok &= sorted(four["prefix_s"]) == sorted(int(v)+eq_h for v in four["pairs"])
        if total == 450:
            eq_ok &= sorted(four["pairs"]) == [112, 112, 113, 113]
    checks["equal_pair_450"] = {"pass": bool(eq_ok), "total_pairs": total,
                                "k4_pairs": None if four is None else list(four["pairs"]),
                                "k4_prefix_s": None if four is None else list(four["prefix_s"])}

    # C. Pair rows respect the half-open prefix and the horizon boundary.
    p = protocol["panel"]
    labels = [f"r{i}" for i in range(len(p["anchor_ids"])+len(p["heldout_ids"]))]
    small_panel = {"region_ids": list(p["region_ids"]), "names": labels}
    pseudo_protocol = {"panel": {"region_ids": list(p["region_ids"]),
                                 "anchor_ids": list(p["anchor_ids"]),
                                 "heldout_ids": list(p["heldout_ids"]),
                                 "region_names_sha256": sha256(json.dumps(
                                     labels, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()}}
    anchors, held = split_indices(small_panel, pseudo_protocol)
    rng = np.random.default_rng(20261214)
    n = 120
    ctx = np.column_stack([np.cumsum(rng.normal(size=(n, len(anchors))), axis=0),
                           rng.normal(size=(n, len(held)))])
    prb = np.column_stack([rng.normal(size=(n, len(anchors))),
                           np.cumsum(rng.normal(size=(n, len(held))), axis=0)])
    view = FishView("edge", ctx, prb, n)
    T = 60
    t = origins([0, T], n, hmax, 1)
    block = pair_block(view, [0, T], hmax, anchors, held)
    rows_ok = (block is not None and len(block[0]) == T-hmax
               and int(t.max())+hmax == T-1 and int(t.min()) == 0
               and int((t+hmax).max()) == T-1)
    extended = pair_block(view, [0, T+1], hmax, anchors, held)
    rows_ok &= extended is not None and len(extended[0]) == T+1-hmax
    checks["half_open_prefix_rows"] = {"pass": bool(rows_ok), "prefix_s": T,
                                       "horizon_s": hmax, "pairs": T-hmax}

    # D. Scaling, declared centers and the shortest local fit never read past their prefix.
    prefix = int(protocol["clock"]["scaling_prefix_s"][1])
    pooled_prefix = int(protocol["model"]["pooled_centering_prefix_s"][1])
    width = len(p["region_ids"])
    raw_ctx = rng.normal(size=(240, width))
    raw_prb = rng.normal(size=(240, width))
    record = type("Record", (), {"context_target": raw_ctx, "probe_target": raw_prb})()
    before = standardize(record, "edge", prefix)
    changed_ctx, changed_prb = raw_ctx.copy(), raw_prb.copy()
    changed_ctx[prefix:] += 17.0
    changed_prb[prefix:] -= 13.0
    changed = standardize(type("Record", (), {"context_target": changed_ctx,
                                              "probe_target": changed_prb})(), "edge", prefix)
    same_scaled = bool(np.array_equal(before.context[:prefix], changed.context[:prefix])
                       and np.array_equal(before.probe[:prefix], changed.probe[:prefix]))
    same_center = bool(np.array_equal(center_pairs(before, [0, prefix], hmax, anchors, held)[0],
                                      center_pairs(changed, [0, prefix], hmax, anchors, held)[0]))
    local_before = fit([pair_block(before, [0, prefix], hmax, anchors, held)], 0.01)
    local_after = fit([pair_block(changed, [0, prefix], hmax, anchors, held)], 0.01)
    same_local = bool(np.array_equal(local_before, local_after))
    later = prefix+40
    changed_ctx2 = raw_ctx.copy()
    changed_ctx2[prefix:later] += 9.0
    changed2 = standardize(type("Record", (), {"context_target": changed_ctx2,
                                               "probe_target": raw_prb})(), "edge", prefix)
    longer_before = fit([pair_block(before, [0, later], hmax, anchors, held)], 0.01)
    longer_after = fit([pair_block(changed2, [0, later], hmax, anchors, held)], 0.01)
    longer_changes = bool(not np.array_equal(longer_before, longer_after))
    pooled_before = center_pairs(before, [0, pooled_prefix], hmax, anchors, held)
    farther_ctx, farther_prb = raw_ctx.copy(), raw_prb.copy()
    farther_ctx[pooled_prefix:] += 5.0
    farther_prb[pooled_prefix:] -= 6.0
    farther = standardize(type("Record", (), {"context_target": farther_ctx,
                                              "probe_target": farther_prb})(), "edge", prefix)
    pooled_after = center_pairs(farther, [0, pooled_prefix], hmax, anchors, held)
    pooled_center_stable = bool(np.array_equal(pooled_before[0], pooled_after[0])
                                and np.array_equal(pooled_before[1], pooled_after[1]))
    checks["no_scaling_or_center_leakage"] = {
        "pass": bool(same_scaled and same_center and same_local and longer_changes
                     and pooled_center_stable),
        "scaling_prefix_s": prefix, "pooled_center_prefix_s": pooled_prefix,
        "prefix_only_scale_and_local_center": bool(same_scaled and same_center),
        "short_local_ignores_later_samples": bool(same_local),
        "longer_local_uses_its_allowed_prefix": longer_changes,
        "pooled_center_ignores_samples_after_its_prefix": pooled_center_stable}

    # E. A pooled fit never sees the target; a target-prefix change only moves the delta.
    p_anchor, q_held = 6, 3
    B = rng.normal(size=(p_anchor, q_held))*0.3
    donors = list(order[:4])
    parts = []
    for _ in donors:
        x = rng.normal(size=(80, p_anchor))
        y = x @ B+rng.normal(scale=0.05, size=(80, q_held))
        parts.append((x, y))
    base_before = fit(parts, 0.01)
    target_x = rng.normal(size=(70, p_anchor))
    target_y = target_x @ B+rng.normal(scale=0.05, size=(70, q_held))
    target_changed = target_x.copy()
    target_changed += 4.0
    pooled_same = bool(np.array_equal(base_before, fit(parts, 0.01)))
    adapted_before, _ = adapt(base_before, [(target_x, target_y)], 0.01)
    adapted_after, _ = adapt(base_before, [(target_changed, target_y)], 0.01)
    target_prefix_moves_delta = bool(not np.array_equal(adapted_before, adapted_after))
    specs = main_draws(protocol, order, hmax)
    no_target = all(target not in window for spec in specs for window in spec["windows"])
    checks["target_never_in_donors"] = {
        "pass": bool(no_target and target not in donors and pooled_same
                     and target_prefix_moves_delta),
        "target_absent_from_all_windows": bool(no_target),
        "pooled_fit_ignores_target_prefix": pooled_same,
        "target_prefix_moves_hierarchical_delta": target_prefix_moves_delta}

    # F. Hierarchical adaptation is exactly zero when the target obeys the pooled map.
    x = rng.normal(size=(90, p_anchor))
    y = x @ B
    adapted, delta = adapt(B, [(x, y)], 0.01)
    checks["hierarchical_zero_delta"] = {"pass": bool(np.allclose(adapted, B, atol=1e-12)
                                                      and np.allclose(delta, 0.0, atol=1e-12)),
                                         "max_abs_delta": float(np.max(np.abs(delta)))}

    # G. Draw losses are averaged, not predictions.
    truth = np.array([0.0, 2.0])
    pred_a, pred_b = np.array([1.0, 1.0]), np.array([-1.0, 3.0])
    loss_a, loss_b = score_prediction(pred_a, truth)[1], score_prediction(pred_b, truth)[1]
    mean_pred_loss = score_prediction((pred_a+pred_b)/2, truth)[1]
    combined = aggregate_draws([loss_a, loss_b], [score_prediction(pred_a, truth)[0],
                                                   score_prediction(pred_b, truth)[0]])
    checks["losses_averaged_not_predictions"] = {
        "pass": bool(np.isclose(combined["mean_rmse"], 1.0)
                     and np.isclose(mean_pred_loss, 0.0)
                     and combined["n_draws"] == 2),
        "per_draw_rmse": [loss_a, loss_b], "mean_loss": combined["mean_rmse"],
        "rmse_of_mean_prediction": mean_pred_loss, "sd_rmse": combined["sd_rmse"]}

    # H. The frozen panel split is a disjoint 38/19 cover and a mismatch is rejected.
    split_ok = len(anchors) == len(p["anchor_ids"]) and len(held) == len(p["heldout_ids"])
    split_ok &= not (set(anchors.tolist()) & set(held.tolist()))
    bad = {"region_ids": list(p["region_ids"])[:-1]+[int(p["region_ids"][-1])+1],
           "names": labels}
    try:
        split_indices(bad, pseudo_protocol)
        rejected = False
    except ValueError:
        rejected = True
    checks["panel_split"] = {"pass": bool(split_ok and rejected),
                             "anchors": int(len(anchors)), "heldout": int(len(held)),
                             "mismatch_rejected": rejected}

    # I. Every main allocation spends exactly the preregistered donor-seconds.
    seconds = {spec["arm"]: spec["donors"]*spec["prefix_s"]
               for spec in allocation_specs(protocol)}
    total = int(protocol["budget"]["total_donor_seconds"])
    checks["exact_donor_seconds"] = {"pass": bool(seconds and all(v == total for v in seconds.values())),
                                     "total_donor_seconds": total, "allocations": seconds}
    return {"schema": "magi_hg.z_pool_scaling.synthetic_validation.v1",
            "checks": checks, "all_pass": all(v["pass"] for v in checks.values())}
