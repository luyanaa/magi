"""Real Z1 OU recovery: uniform, spatial, and finite-horizon Riccati layouts.

All placements are frozen before development scoring. The same budgets,
pre-gap history, recovery targets, and never-assimilated probes are used.
Taxis is not in the manifest-verified input file set.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder.riccati_sensor_selection import select_task_riccati_greedy  # noqa: E402

if __package__:
    from . import z1_calcium_occlusion as z1, z1_ou_recovery_sweep as sweep, zapbench_z1_data as data
    from .z1_calcium_models import Model, fit_direct_ou
    from .z1_recovery_riccati import OUTraceObjective, posterior_path, select_nested
else:
    import z1_calcium_occlusion as z1
    import z1_ou_recovery_sweep as sweep
    import zapbench_z1_data as data
    from z1_calcium_models import Model, fit_direct_ou
    from z1_recovery_riccati import OUTraceObjective, posterior_path, select_nested

BUDGETS = (64, 128, 256)
SEEDS = tuple(sweep.BUDGET_SEED + i for i in range(8))
TASK_FRAMES = 5
SHORTLIST = 8


@dataclass(frozen=True)
class Event:
    condition: str
    first_frame: int
    restored_y: np.ndarray
    targets: np.ndarray
    no_gap: sweep.State
    after_gap: dict[int, sweep.State]


def _controls(lower_x: np.ndarray, eligible: np.ndarray):
    eligible_cells = np.flatnonzero(eligible)
    half_cells = [np.flatnonzero(eligible & side) for side in (lower_x, ~lower_x)]
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(eligible_cells)
        rng = np.random.default_rng(seed)  # same x split and first seed as the previous sweep
        halves = np.stack([rng.permutation(cells) for cells in half_cells], axis=1).ravel()
        yield "uniform", seed, order[:BUDGETS[-1]]
        yield "spatial", seed, halves[:BUDGETS[-1]]


def _gap_covariances(model: Model, whitened: np.ndarray) -> np.ndarray:
    """Fit-derived schedule covariances; no fluorescence is an input."""
    a = model.transition.diagonal()
    scale = a[:, None] * a
    info = whitened.T @ whitened
    before = {sweep.RESTORE_START - g: g for g in sweep.GAPS}
    out = {}
    for count, P in enumerate(posterior_path(scale, model.innovation, model.stationary,
                                             info, max(before)), start=1):
        if count in before:
            gap = before[count]
            out[gap] = sweep._predictor(model, gap)((np.zeros(len(a)), P))[1]
    return np.stack([out[g] for g in sweep.GAPS])


def _audit(model: Model, objective: OUTraceObjective, H: np.ndarray, r: np.ndarray) -> dict:
    # Single-gap exact scorer independent of the batched shortlist implementation.
    small = OUTraceObjective(model.transition.diagonal(), model.innovation,
                             objective.priors[:1], objective.weight, TASK_FRAMES)
    indices = np.linspace(0, len(H) - 1, 8, dtype=int)
    sub, noise = H[indices], r[indices]
    white = sub / np.sqrt(noise[:, None])
    order, risks = select_nested(small, white, 3, len(indices))
    exact, diag = select_task_riccati_greedy(
        model.transition, model.innovation, sub, noise, 3, P0=small.priors[0],
        W=objective.weight, step_weights=np.full(TASK_FRAMES, 1.0 / TASK_FRAMES))
    np.testing.assert_array_equal(np.sort(order), np.flatnonzero(exact))
    np.testing.assert_allclose(risks[-1], diag["task_risk"], rtol=1e-9, atol=1e-10)
    # Central finite difference checks every gap and all time weights in the adjoint.
    J = white[:4].T @ white[:4]
    direction = np.outer(white[1], white[1])
    eps = 1e-4
    lo, hi = objective.risks(np.stack((J - eps * direction, J + eps * direction)))
    numerical = (lo - hi) / (2 * eps)
    analytic = float(np.sum(objective.marginal_matrix(J) * direction))
    np.testing.assert_allclose(numerical, analytic, atol=2e-8, rtol=2e-6)
    return {"exact_small_candidate_mask_match": True, "exact_risk_abs_error": float(abs(risks[-1] - diag["task_risk"])),
            "multi_gap_gradient_abs_error": float(abs(analytic - numerical))}


def _events(records, spans, center, scale, probe, projection, model: Model) -> list[Event]:
    predict = sweep._predictor(model, 1)
    gap_steps = {g: sweep._predictor(model, g) for g in sweep.GAPS}
    events = []
    for rec, span in zip(records, spans, strict=True):
        if len(rec.dev_test) < sweep.WINDOW:
            raise ValueError(f"No complete locked development window for {rec.name}")
        for lo in range(0, len(rec.dev_test) - sweep.WINDOW + 1, sweep.WINDOW):
            y = (rec.dev_test[lo:lo + sweep.WINDOW] - center) / scale
            prefix = sweep._prefix(predict, model.stationary,
                                   sweep.Readings.prepare(projection, y[:sweep.RESTORE_START]))
            restored = y[sweep.RESTORE_START:].copy()
            events.append(Event(rec.name, span["dev_test"][0] + lo, restored, restored[:, probe],
                                prefix[sweep.RESTORE_START],
                                {g: step(prefix[sweep.RESTORE_START - g]) for g, step in gap_steps.items()}))
    return events


def _measure(projection: z1.Projection, events: list[Event], predict, readout: np.ndarray) -> list[dict]:
    rows = []
    for e in events:
        obs = sweep.Readings.prepare(projection, e.restored_y)
        no_gap, _ = sweep._restore(predict, e.no_gap, obs, readout)
        ref_mse = sweep._mse(no_gap, e.targets)
        for g, initial in e.after_gap.items():
            post, nis = sweep._restore(predict, initial, obs, readout)
            error = sweep._mse(post, e.targets)
            paired = sweep._mse(post, no_gap)
            rows.append({"condition": e.condition, "first_frame": e.first_frame, "gap_frames": g,
                         "early_mse": float(error[:TASK_FRAMES].mean()), "full_mse": float(error.mean()),
                         "no_gap_early_mse": float(ref_mse[:TASK_FRAMES].mean()),
                         "recovery_frame": z1._recover(np.sqrt(paired)), "nis_per_observed_cell": nis})
    return rows


def _summary(rows: list[dict]) -> dict:
    onsets = [r["recovery_frame"] for r in rows if r["recovery_frame"] is not None]
    return {"n_window_gap_pairs": len(rows), "early_rmse": float(np.sqrt(z1._balanced(rows, "early_mse"))),
            "full_rmse": float(np.sqrt(z1._balanced(rows, "full_mse"))),
            "no_gap_early_rmse": float(np.sqrt(z1._balanced(rows, "no_gap_early_mse"))),
            "early_mse_by_condition": {c: float(v) for c, v in z1._condition_means(rows, "early_mse").items()},
            "onset_within_first_five": sum(f < TASK_FRAMES for f in onsets), "right_censored": len(rows) - len(onsets),
            "nis_per_observed_cell": float(z1._balanced(rows, "nis_per_observed_cell"))}


def run(root: Path, segmentation: Path) -> dict:
    start = time.perf_counter()
    records = data.load_development(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    ids = np.asarray(contract["channel_ids"])
    x = z1._soma_x(segmentation, ids)
    _, _, probe = z1._masks(x)
    eligible, lower_x = ~probe, x < np.median(x)
    lock = {"input_sha256": manifest["contract_sha256"], "segmentation_sha256": z1.SEGMENTATION_SHA256,
            "trace_sha256_by_condition": {k: v["array_sha256"] for k, v in manifest["trace_audit"].items()},
            "reserved_conditions": contract["reserved_conditions"], "n_animals": 1,
            "conditions": [rec.name for rec in records], "model": "direct_ou", "rank": z1.RANK,
            "dt_s_nominal": data.DT_S, "window_frames": sweep.WINDOW, "restore_start": sweep.RESTORE_START,
            "restore_frames": z1.RESTORE, "gaps": sweep.GAPS, "budgets": BUDGETS, "seeds": SEEDS,
            "probe_trace_ids": ids[probe].tolist(), "probe_weight": "fit probe loading Gram / probe count",
            "task_frames": TASK_FRAMES, "task_weights": "equal gap and step weights",
            "riccati_shortlist": SHORTLIST, "recovery_rms_training_sd": z1.RECOVERY_RMS,
            "recovery_consecutive_frames": z1.RECOVERY_STREAK}
    lock_sha = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
    print(f"[Z1 selections] locked {lock_sha}; taxis sealed", flush=True)

    center, scale, V, r, z_train = z1._fit_chart(records)
    model = fit_direct_ou(z_train, np.square(V).T @ r, data.DT_S)
    readout = V[probe]
    eligible_cells = np.flatnonzero(eligible)
    H, R = V[eligible], r[eligible]
    whitened = H / np.sqrt(R[:, None])
    covariances = _gap_covariances(model, whitened)
    objective = OUTraceObjective(model.transition.diagonal(), model.innovation, covariances,
                                 readout.T @ readout / len(readout), TASK_FRAMES)
    audit = _audit(model, objective, H, R)
    ranked, risk_curve = select_nested(objective, whitened, BUDGETS[-1], SHORTLIST)
    orders = [*_controls(lower_x, eligible), ("riccati", None, eligible_cells[ranked])]

    # Build and score every layout in model units before constructing test windows.
    layouts = []
    for k in BUDGETS:
        for method, seed, order in orders:
            mask = np.zeros(len(ids), dtype=bool)
            mask[order[:k]] = True
            if mask.sum() != k or np.any(mask & probe):
                raise ValueError("Recovery masks must match budget and exclude every probe")
            p = z1._projection(V, r, mask)
            info = p.loading.T @ p.loading
            risk = float(objective.risks(info[None])[0])
            if method == "riccati":
                np.testing.assert_allclose(risk, risk_curve[k], atol=1e-10, rtol=1e-9)
            layouts.append((k, method, seed, p, risk))
    layout_ids = [ids[p.cells].tolist() for _, _, _, p, _ in layouts]
    layout_sha = hashlib.sha256(json.dumps(layout_ids).encode()).hexdigest()
    print(f"[Z1 selections] froze {len(layouts)} layouts: {layout_sha}", flush=True)

    events = _events(records, contract["development_conditions"], center, scale, probe,
                     z1._projection(V, r, eligible), model)
    observed_covariances = np.stack([events[0].after_gap[g][1] for g in sweep.GAPS])
    np.testing.assert_allclose(observed_covariances, covariances, atol=1e-9, rtol=1e-9)
    audit["design_vs_real_prefix_cov_abs_error"] = float(np.max(np.abs(observed_covariances - covariances)))
    predict = sweep._predictor(model, 1)
    scored = []
    for (k, method, seed, p, risk), selected in zip(layouts, layout_ids, strict=True):
        rows = _measure(p, events, predict, readout)
        scored.append({"budget": k, "method": method, "seed": seed, "lower_x": int(lower_x[p.cells].sum()),
                       "trace_ids": selected, "task_trace_risk": risk, "summary": _summary(rows), "event_scores": rows})

    comparisons = {}
    for k in BUDGETS:
        comparisons[k] = {}
        for method in ("uniform", "spatial", "riccati"):
            entries = [layout for layout in scored if layout["budget"] == k and layout["method"] == method]
            rows = [row for entry in entries for row in entry["event_scores"]]
            early = [e["summary"]["early_rmse"] for e in entries]
            comparisons[k][method] = {"n_layouts": len(entries), "mean_task_trace_risk": float(np.mean([e["task_trace_risk"] for e in entries])),
                                       "early_rmse_range_across_layouts": [min(early), max(early)], **_summary(rows),
                                       "by_gap": {g: _summary([row for row in rows if row["gap_frames"] == g]) for g in sweep.GAPS}}
    return {"schema": "magi_v2.z1_ou_sensor_selection.v1", "scope": "single fish, within-condition development, full-frame artificial gaps",
            "protocol": lock, "protocol_sha256": lock_sha, "layout_sha256": layout_sha, "n_windows": len(events),
            "training_decay_s": model.fitted_decay_s[0], "numerical_audit": audit,
            "riccati_risk_curve": risk_curve.tolist(), "comparisons": comparisons,
            "layouts": scored, "elapsed_s": time.perf_counter() - start}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.segmentation)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for k, methods in result["comparisons"].items():
        print(f"[Z1 selections] k={k}; first-five probe RMSE " + ", ".join(
            f"{method}={m['early_rmse']:.4f}" for method, m in methods.items()), flush=True)


if __name__ == "__main__":
    main()
