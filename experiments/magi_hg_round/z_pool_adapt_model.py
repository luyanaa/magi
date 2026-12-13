"""Strong-shrinkage hierarchical adaptation for the frozen 22-fish Z-Pool cohort."""
from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from typing import Sequence

import numpy as np

from . import z_pool_scaling_model as zps


def _cand_key(cand: str | float) -> str:
    if isinstance(cand, str):
        return cand
    val = float(cand)
    return str(int(val)) if val.is_integer() else str(val)


def purged_cv_folds(n_pairs: int, h: int, n_folds: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding chronological folds strictly inside [0, b) with target-horizon purge."""
    val_start = max(int(h) + 10, int(n_pairs) // 2)
    zps._require(val_start < n_pairs, "no validation rows inside target prefix")
    val_indices = np.arange(val_start, n_pairs, dtype=np.int64)
    blocks = np.array_split(val_indices, n_folds)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for blk in blocks:
        zps._require(len(blk) >= 5, "validation block smaller than floor 5")
        v0 = int(blk[0])
        train_last = v0 - int(h)
        zps._require(train_last >= 10, "purged training fold smaller than floor 11")
        train_idx = np.arange(0, train_last + 1, dtype=np.int64)
        zps._require(int(train_idx[-1]) + int(h) <= v0, "training target overlaps validation")
        folds.append((train_idx, blk.astype(np.int64)))
    return folds


def _candidate_coef(
    kind: str,
    cand: str | float,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    b_pop: np.ndarray,
) -> np.ndarray:
    if isinstance(cand, str) and cand == "inf":
        return b_pop.copy() if kind == "hier" else np.zeros_like(b_pop)
    lam = float(cand)
    if kind == "hier":
        coef, _ = zps.adapt(b_pop, [(x_tr, y_tr)], lam)
        return coef
    if kind == "local":
        return zps.fit([(x_tr, y_tr)], lam)
    raise ValueError(f"unknown CV selector kind: {kind}")


def select_cv(
    kind: str,
    x_full: np.ndarray,
    y_full: np.ndarray,
    b_pop: np.ndarray,
    h: int,
    candidates: Sequence[str | float],
    n_folds: int = 4,
) -> tuple[str | float, np.ndarray, dict[str, float]]:
    """Select regularization by minimum purged 4-fold SSE and refit on the full prefix."""
    folds = purged_cv_folds(len(x_full), h, n_folds=n_folds)
    sse_by_cand: dict[str, float] = {}
    best_cand = candidates[0]
    best_sse = float("inf")
    for cand in candidates:
        total_sse = 0.0
        for tr_idx, va_idx in folds:
            x_tr, y_tr = x_full[tr_idx], y_full[tr_idx]
            x_va, y_va = x_full[va_idx], y_full[va_idx]
            xc, yc = x_tr.mean(axis=0), y_tr.mean(axis=0)
            coef = _candidate_coef(kind, cand, x_tr, y_tr, b_pop)
            pred = zps.predict(coef, x_va, xc, yc)
            total_sse += float(np.sum(np.square(pred - y_va)))
        key = _cand_key(cand)
        sse_by_cand[key] = total_sse
        if total_sse < best_sse:
            best_sse = total_sse
            best_cand = cand
    final_coef = _candidate_coef(kind, best_cand, x_full, y_full, b_pop)
    return best_cand, final_coef, sse_by_cand


def _summary_pair(rows: dict, candidate: str, reference: str, condition: str, h: int) -> dict:
    return zps.pair_summary(rows, candidate, reference, condition, h)


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scaling = (int(clock["scaling_prefix_s"][0]), int(clock["scaling_prefix_s"][1]))
    donor_interval = tuple(int(v) for v in clock["donor_spontaneous_s"])
    stride = int(clock["origin_stride_s"])
    pop_ridge = float(model["population_base"]["ridge"])
    local_fixed_ridge = float(model["local_fixed_ridge"])
    penalties = [float(v) for v in model["penalties"]]
    cv_cfg = model["cv"]
    candidates: list[str | float] = [
        v if isinstance(v, str) else float(v) for v in cv_cfg["candidates"]
    ]
    n_folds = int(cv_cfg["n_folds"])
    conditions = (
        ("spontaneous", tuple(int(v) for v in clock["target_spontaneous_s"])),
        ("transferred", tuple(int(v) for v in clock["target_transferred_s"])),
    )

    anchors, held = zps.split_indices(panel, protocol)
    scored_stop = int(clock["target_transferred_s"][1])
    views: dict[str, zps.FishView] = {}
    unavailable: dict[str, str] = {}
    for name in fish:
        if name not in records:
            unavailable[name] = "missing_record"
            continue
        try:
            view = zps.standardize(records[name], name, scaling[1])
        except (ValueError, TypeError) as err:
            unavailable[name] = str(err)
            continue
        if view.n < scored_stop or view.context.shape[1] != len(panel["region_ids"]):
            unavailable[name] = "incompatible_record"
            continue
        views[name] = view

    donor_blocks: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for name, view in views.items():
        for h in h_list:
            blk = zps.pair_block(view, donor_interval, h, anchors, held)
            zps._require(blk is not None, f"empty donor block for {name}")
            donor_blocks[(name, h)] = blk

    rows: dict[str, dict] = {}
    cv_selections: dict[str, dict] = {}
    all_contained = True
    all_donors_exclude_target = True
    all_folds_valid = True

    for name in fish:
        if name not in views:
            rows[name] = {"status": "unavailable", "reason": unavailable[name], "conditions": {}}
            continue
        view = views[name]
        donors = [d for d in fish if d != name and d in views]
        all_donors_exclude_target &= (name not in donors)
        rows[name] = {"status": "scored", "n_donors": len(donors), "conditions": {}}
        cv_selections[name] = {}

        test_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for cond, interval in conditions:
            rows[name]["conditions"][cond] = {"horizons": {}}
            for h in h_list:
                t = zps.origins(interval, view.n, h, stride)
                all_contained &= bool(len(t) > 0 and t[0] >= interval[0] and (t[-1] + h) < interval[1])
                test_cache[(cond, h)] = (
                    t,
                    view.context[t][:, anchors],
                    view.probe[t + h][:, held],
                    view.probe[t][:, held],
                )
                rows[name]["conditions"][cond]["horizons"][str(h)] = {
                    "origins": t.tolist(),
                    "n_origins": int(len(t)),
                    "n_regions": int(len(held)),
                    "arms": {},
                }

        for h in h_list:
            b_pop = zps.fit([donor_blocks[(d, h)] for d in donors], pop_ridge)
            cv_selections[name][str(h)] = {}

            for cond, _ in conditions:
                _, _, y_true, y_pers = test_cache[(cond, h)]
                mse_p, rmse_p = zps.score_prediction(y_pers, y_true)
                rows[name]["conditions"][cond]["horizons"][str(h)]["arms"]["persistence"] = {
                    "mean_rmse": rmse_p,
                    "mean_mse": mse_p,
                }

            for b in budgets:
                t_fit = zps.origins([0, b], view.n, h, 1)
                all_contained &= bool(len(t_fit) == b - h and t_fit[-1] + h < b)
                blk = zps.pair_block(view, [0, b], h, anchors, held)
                zps._require(blk is not None, f"empty target prefix block b={b}, h={h}")
                x_tr, y_tr = blk
                xc, yc, cnt = zps.center_pairs(view, [0, b], h, anchors, held)
                zps._require(cnt == len(x_tr), "center pair count mismatch")

                folds = purged_cv_folds(len(x_tr), h, n_folds=n_folds)
                for tr_idx, va_idx in folds:
                    all_folds_valid &= (int(tr_idx[-1]) + h <= int(va_idx[0]))

                sel_h, coef_h_cv, _ = select_cv("hier", x_tr, y_tr, b_pop, h, candidates, n_folds)
                sel_l, coef_l_cv, _ = select_cv("local", x_tr, y_tr, b_pop, h, candidates, n_folds)
                cv_selections[name][str(h)][str(b)] = {
                    "hier_cv": _cand_key(sel_h),
                    "local_cv": _cand_key(sel_l),
                }

                arm_coefs: dict[str, np.ndarray] = {
                    f"pooled_b{b}": b_pop,
                    f"local_fixed_b{b}": zps.fit([(x_tr, y_tr)], local_fixed_ridge),
                    f"local_cv_b{b}": coef_l_cv,
                    f"hier_cv_b{b}": coef_h_cv,
                }
                for lam in penalties:
                    coef_lam, _ = zps.adapt(b_pop, [(x_tr, y_tr)], lam)
                    arm_coefs[f"hier_lam{_cand_key(lam)}_b{b}"] = coef_lam

                for cond, _ in conditions:
                    _, x_te, y_te, _ = test_cache[(cond, h)]
                    arms_out = rows[name]["conditions"][cond]["horizons"][str(h)]["arms"]
                    for arm_name, coef in arm_coefs.items():
                        pred = zps.predict(coef, x_te, xc, yc)
                        mse, rmse = zps.score_prediction(pred, y_te)
                        arms_out[arm_name] = {"mean_rmse": rmse, "mean_mse": mse}

    # Build summary tables across conditions, horizons, and arm pairs.
    summary: dict[str, dict] = {}
    all_arms = sorted(
        {
            arm
            for row in rows.values()
            if row["status"] == "scored"
            for cond in ("spontaneous", "transferred")
            for h_dict in row["conditions"][cond]["horizons"].values()
            for arm in h_dict["arms"]
        }
    )

    pair_specs: list[tuple[str, str]] = []
    for item in protocol["evaluation"]["primary"]["comparisons"]:
        pair_specs.append((str(item["candidate"]), str(item["reference"])))
    for b in budgets:
        for lam in penalties:
            tag = _cand_key(lam)
            pair_specs.append((f"hier_lam{tag}_b{b}", f"pooled_b{b}"))
            pair_specs.append((f"hier_lam{tag}_b{b}", f"local_cv_b{b}"))
            pair_specs.append((f"hier_lam{tag}_b{b}", f"local_fixed_b{b}"))
        pair_specs.append((f"local_cv_b{b}", f"local_fixed_b{b}"))
        pair_specs.append((f"pooled_b{b}", f"local_fixed_b{b}"))
        pair_specs.append((f"pooled_b{b}", "persistence"))
    pair_specs = list(dict.fromkeys(pair_specs))

    for cond in ("spontaneous", "transferred"):
        summary[cond] = {}
        for h in h_list:
            arm_stats = {
                arm: stat
                for arm in all_arms
                if (stat := zps._arm_summary(rows, arm, cond, h)) is not None
            }
            pairs = {
                f"{c}_vs_{r}": _summary_pair(rows, c, r, cond, h)
                for c, r in pair_specs
                if c in arm_stats and r in arm_stats
            }
            summary[cond][str(h)] = {"arms": arm_stats, "pairs": pairs}

    primary_cfg = protocol["evaluation"]["primary"]
    p_cond = str(primary_cfg["condition"])
    p_h = str(int(primary_cfg["horizon_s"]))
    primary_comps = [
        {
            "id": str(item["id"]),
            "candidate": str(item["candidate"]),
            "reference": str(item["reference"]),
            "result": summary[p_cond][p_h]["pairs"].get(f"{item['candidate']}_vs_{item['reference']}"),
        }
        for item in primary_cfg["comparisons"]
    ]

    cv_histograms: dict[str, dict] = {}
    for h in h_list:
        cv_histograms[str(h)] = {}
        for b in budgets:
            h_counts = Counter(
                cv_selections[n][str(h)][str(b)]["hier_cv"] for n in views
            )
            l_counts = Counter(
                cv_selections[n][str(h)][str(b)]["local_cv"] for n in views
            )
            cv_histograms[str(h)][str(b)] = {
                "hier_cv": dict(sorted(h_counts.items())),
                "local_cv": dict(sorted(l_counts.items())),
            }

    return {
        "fold_admission": {
            "expected_fish": len(fish),
            "scored_fish": len(views),
            "unavailable": unavailable,
            "complete": len(views) == int(protocol["acceptance"]["required_fish"]),
            "imputation": False,
        },
        "checks": {
            "origin_interval_containment": all_contained,
            "donors_exclude_target": all_donors_exclude_target,
            "purged_cv_folds_valid": all_folds_valid,
            "fixed_scaling_prefix_s": scaling[1],
            "no_imputation": True,
            "synthetic": synthetic_validation(protocol),
            "admission": admission or {},
        },
        "cv_selections": cv_selections,
        "cv_histograms": cv_histograms,
        "rows": rows,
        "summary": summary,
        "primary": {
            "condition": p_cond,
            "horizon_s": int(p_h),
            "comparisons": primary_comps,
            "rule": "Equal-fish median relative gain, mean relative gain and wins only; no p-values or promotion.",
        },
    }


def synthetic_validation(protocol: dict) -> dict:
    """Deterministic checks covering purged CV, prefix containment and shrinkage recovery."""
    rng = np.random.default_rng(20261217)
    budgets = [int(v) for v in protocol["clock"]["local_budgets_s"]]
    horizons = [int(v) for v in protocol["clock"]["horizons_s"]]
    candidates = [
        v if isinstance(v, str) else float(v) for v in protocol["model"]["cv"]["candidates"]
    ]
    n_folds = int(protocol["model"]["cv"]["n_folds"])

    # 1. Purged CV gap invariant across all (b, h).
    fold_ok = True
    for b in budgets:
        for h in horizons:
            folds = purged_cv_folds(b - h, h, n_folds=n_folds)
            for tr, va in folds:
                fold_ok &= len(tr) >= 11 and len(va) >= 5 and int(tr[-1]) + h <= int(va[0])

    # 2. Zero prefix leakage for scaling [0,60) and budget b fits/CV/centers.
    p = protocol["panel"]
    labels = [f"r{i}" for i in range(len(p["region_ids"]))]
    small_panel = {"region_ids": list(p["region_ids"]), "names": labels}
    pseudo_protocol = {
        "panel": {
            "region_ids": list(p["region_ids"]),
            "anchor_ids": list(p["anchor_ids"]),
            "heldout_ids": list(p["heldout_ids"]),
            "region_names_sha256": sha256(
                json.dumps(labels, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest(),
        }
    }
    anchors, held = zps.split_indices(small_panel, pseudo_protocol)
    raw_ctx = rng.normal(size=(240, len(labels)))
    raw_prb = rng.normal(size=(240, len(labels)))
    v0 = zps.standardize(type("R", (), {"context_target": raw_ctx, "probe_target": raw_prb})(), "s", 60)
    mut_ctx, mut_prb = raw_ctx.copy(), raw_prb.copy()
    mut_ctx[60:] += 15.0
    mut_prb[60:] -= 12.0
    v1 = zps.standardize(type("R", (), {"context_target": mut_ctx, "probe_target": mut_prb})(), "s", 60)
    scale_isolated = bool(
        np.array_equal(v0.context[:60], v1.context[:60])
        and np.array_equal(v0.probe[:60], v1.probe[:60])
    )
    b60_0 = zps.pair_block(v0, [0, 60], 15, anchors, held)
    b60_1 = zps.pair_block(v1, [0, 60], 15, anchors, held)
    b_pop = rng.normal(scale=0.1, size=(len(anchors), len(held)))
    sel0, c0, _ = select_cv("hier", b60_0[0], b60_0[1], b_pop, 15, candidates, n_folds)
    sel1, c1, _ = select_cv("hier", b60_1[0], b60_1[1], b_pop, 15, candidates, n_folds)
    prefix_isolated = bool(scale_isolated and sel0 == sel1 and np.array_equal(c0, c1))

    # 3. Endpoints: 'inf' equals B_pop for hier and 0 for local.
    c_inf_h = _candidate_coef("hier", "inf", b60_0[0], b60_0[1], b_pop)
    c_inf_l = _candidate_coef("local", "inf", b60_0[0], b60_0[1], b_pop)
    c_lam100, _ = zps.adapt(b_pop, [b60_0], 100.0)
    c_lam001, _ = zps.adapt(b_pop, [b60_0], 0.01)
    endpoints_ok = bool(
        np.array_equal(c_inf_h, b_pop)
        and np.allclose(c_inf_l, 0.0)
        and np.linalg.norm(c_lam100 - b_pop) < np.linalg.norm(c_lam001 - b_pop)
    )

    # 4. Synthetic regimes:
    # (a) Target obeys B_pop with small noise at b=60 -> strong shrinkage & beats local_cv/local_fixed.
    x_s = rng.normal(size=(45, len(anchors)))
    y_s = x_s @ b_pop + rng.normal(scale=0.05, size=(45, len(held)))
    sel_shared, coef_shared, _ = select_cv("hier", x_s, y_s, b_pop, 15, candidates, n_folds)
    _, coef_lcv_s, _ = select_cv("local", x_s, y_s, b_pop, 15, candidates, n_folds)
    coef_lfix_s = zps.fit([(x_s, y_s)], 0.01)
    x_te_s = rng.normal(size=(100, len(anchors)))
    y_te_s = x_te_s @ b_pop + rng.normal(scale=0.05, size=(100, len(held)))
    mse_hs = float(np.mean(np.square(x_te_s @ coef_shared - y_te_s)))
    mse_lcv = float(np.mean(np.square(x_te_s @ coef_lcv_s - y_te_s)))
    mse_lfix = float(np.mean(np.square(x_te_s @ coef_lfix_s - y_te_s)))
    shared_ok = bool(
        (sel_shared == "inf" or float(sel_shared) >= 10.0)
        and mse_hs < mse_lcv
        and mse_hs < mse_lfix
    )

    # (b) Target strongly deviates from B_pop with rich b=180 signal -> adapts and beats pooled.
    b_true = b_pop + rng.normal(scale=0.4, size=b_pop.shape)
    x_d = rng.normal(size=(165, len(anchors)))
    y_d = x_d @ b_true + rng.normal(scale=0.1, size=(165, len(held)))
    sel_dev, coef_dev, _ = select_cv("hier", x_d, y_d, b_pop, 15, candidates, n_folds)
    x_te_d = rng.normal(size=(100, len(anchors)))
    y_te_d = x_te_d @ b_true + rng.normal(scale=0.1, size=(100, len(held)))
    mse_hd = float(np.mean(np.square(x_te_d @ coef_dev - y_te_d)))
    mse_pop = float(np.mean(np.square(x_te_d @ b_pop - y_te_d)))
    dev_ok = bool(sel_dev != "inf" and mse_hd < mse_pop)

    checks = {
        "purged_cv_folds": {"pass": bool(fold_ok)},
        "prefix_and_scaling_isolation": {"pass": bool(prefix_isolated)},
        "shrinkage_endpoints": {"pass": bool(endpoints_ok)},
        "shared_regime_strong_shrinkage": {"pass": bool(shared_ok), "selected": str(sel_shared)},
        "deviating_regime_adapts": {"pass": bool(dev_ok), "selected": str(sel_dev)},
    }
    return {
        "schema": "magi_hg.z_pool_adapt.synthetic_validation.v1",
        "checks": checks,
        "all_pass": all(v["pass"] for v in checks.values()),
    }
