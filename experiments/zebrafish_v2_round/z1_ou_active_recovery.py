"""Frozen OU placement audit and active recovery on previously used ZAPBench dev windows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import z1_audit_probe_panel as panel, z1_ou_sensor_selection as previous
    from . import z1_recovery_schedule as schedule, z1_recovery_statistics as stats
else:
    import z1_audit_probe_panel as panel
    import z1_ou_sensor_selection as previous
    import z1_recovery_schedule as schedule
    import z1_recovery_statistics as stats

z1, sweep, data = previous.z1, previous.sweep, previous.data
FROZEN_PROTOCOL = "acef99333728ca29032ffd8badc1941ab45b06089609ded84e38f96bfef8ae94"
FROZEN_LAYOUTS = "63355f6f10b1190befb28c42a87df706f7c10419dfc457d87b98c7d9f9053583"
BUDGET, REFERENCE = 128, 256
EARLY, FRAMES, GAPS = previous.TASK_FRAMES, z1.RESTORE, sweep.GAPS
WEIGHTS = np.r_[np.full(EARLY, 0.5 / EARLY), np.full(FRAMES - EARLY, 0.5 / (FRAMES - EARLY))]


def _sha(obj, *, sort_keys: bool = False) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=sort_keys).encode()).hexdigest()


def _frozen(path: Path, manifest: dict, probe_ids: np.ndarray, eligible_ids: np.ndarray) -> tuple[dict, dict]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    contract, layouts = artifact["protocol"], artifact["layouts"]
    if (artifact["schema"] != "magi_v2.z1_ou_sensor_selection.v1"
            or artifact["protocol_sha256"] != FROZEN_PROTOCOL or _sha(contract, sort_keys=True) != FROZEN_PROTOCOL
            or artifact["layout_sha256"] != FROZEN_LAYOUTS or _sha([row["trace_ids"] for row in layouts]) != FROZEN_LAYOUTS
            or contract["input_sha256"] != manifest["contract_sha256"]
            or contract["trace_sha256_by_condition"] != {k: v["array_sha256"] for k, v in manifest["trace_audit"].items()}
            or contract["probe_trace_ids"] != probe_ids.tolist()):
        raise ValueError("Inputs or layouts differ from the frozen OU design")
    by_trace = {v: i for i, v in enumerate(eligible_ids.tolist())}
    saved = {(row["method"], row["budget"], row["seed"]): row for row in layouts}
    wanted = {("riccati", BUDGET, None), *(("uniform", k, s) for s in previous.SEEDS for k in (BUDGET, REFERENCE))}
    masks = {key: np.array([by_trace[v] for v in saved[key]["trace_ids"]]) for key in wanted}
    return masks, saved


def _plans(design: schedule.RecoveryDesign, priors: np.ndarray, masks: dict) -> dict[str, np.ndarray]:
    def fixed(cells):
        return np.broadcast_to(cells, (FRAMES, len(cells)))

    def common(plans):
        return np.stack([np.broadcast_to(plan, (len(GAPS), *plan.shape)) for plan in plans])

    fixed_r = fixed(masks["riccati", BUDGET, None])
    rotating = []
    for seed in previous.SEEDS:
        perm = np.random.default_rng(seed).permutation(len(design.white))
        for k in (BUDGET, REFERENCE):
            np.testing.assert_array_equal(np.sort(perm[:k]), masks["uniform", k, seed])
        rotating.append(np.sort(perm[:FRAMES * BUDGET].reshape(FRAMES, BUDGET), axis=1))
    online = np.stack([design.rollout(P, FRAMES, BUDGET) for P in priors])
    menu = np.concatenate((fixed_r[None], online))
    scheduled = np.stack([schedule.optimize(design, P[None], plan, menu, WEIGHTS) for P, plan in zip(priors, online, strict=True)])
    shared_mean = schedule.optimize(design, priors, fixed_r, menu, WEIGHTS)
    shared_robust = schedule.optimize(design, priors, fixed_r, menu, WEIGHTS,
                                     schedule.RISK_MEAN_WEIGHT, schedule.SWITCH_WEIGHT)
    load_order = np.argsort(-np.einsum("ij,ij->i", design.white, design.white), kind="stable")
    return {"fixed_random": common([fixed(masks["uniform", BUDGET, s]) for s in previous.SEEDS]),
            "fixed_random_256": common([fixed(masks["uniform", REFERENCE, s]) for s in previous.SEEDS]),
            "rotating_random": common(rotating), "fixed_riccati": common([fixed_r]),
            "noise_weighted_loading": common([fixed(np.sort(load_order[:BUDGET]))]),
            "online_riccati": online[None], "scheduled_riccati": scheduled[None],
            "shared_mean_riccati": common([shared_mean]), "shared_risk_cost_riccati": common([shared_robust])}


def _walk(design, decay, loading, inverse_noise, observations, state, plan, *, arrivals=None, advance_on_ack=False):
    """Choose a mask before delivery; the second state is the full-delivery counterfactual."""
    mean, P = state
    path = np.empty((*mean.shape[:-1], FRAMES, len(decay)))
    budget = BUDGET if plan is None else plan.shape[1]
    used = np.empty((FRAMES, budget), dtype=int) if plan is None or advance_on_ack else plan
    cursor = 0
    for t in range(FRAMES):
        if plan is None:
            used[t] = design.greedy(P[0], budget)
        elif advance_on_ack:
            used[t] = plan[cursor]
        cells = used[t]
        arrived = arrivals is None or bool(arrivals[t])
        cursor += arrived
        H = loading[cells]
        if not arrived:
            missed = design.scale * P[0] + design.noise
        updated = slice(None) if arrived else slice(1, 2)
        P = design.update(P[updated], design.information(cells))
        K = P @ (H.T * inverse_noise[cells])
        mean = mean * decay
        mean[updated] += (observations[:, t, cells] - mean[updated] @ H.T) @ K.swapaxes(-1, -2)
        if not arrived:
            P = np.concatenate((missed[None], P))
        path[..., t, :] = mean
    return path, P, used


def _readout(probes: dict, spans: list, events: list, z_train: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    train = np.concatenate([probes[row["name"]][:row["train"][1] - row["train"][0]] for row in spans], dtype=np.float64)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-6)
    H = np.linalg.lstsq(np.concatenate(z_train), (train - center) / scale, rcond=None)[0].T
    starts = {row["name"]: row["train"][0] for row in spans}
    targets = []
    for e in events:
        lo = e.first_frame + sweep.RESTORE_START - starts[e.condition]
        targets.append((probes[e.condition][lo:lo + FRAMES] - center) / scale)
    return H, np.stack(targets)


def _score(design, decay, loading, noise, observations, states, panels, plan, *, online=False) -> tuple[dict, dict, float]:
    n = len(observations)
    mse = {name: np.empty((*plan.shape[:2], n, 2)) for name in panels}
    onsets = {name: np.empty((*plan.shape[:2], n), dtype=int) for name in panels}
    inverse_noise = 1 / noise
    replay_error = 0.0
    for i, layout in enumerate(plan):
        for g, (cells, init) in enumerate(zip(layout, states, strict=True)):
            path, cov, masks = _walk(design, decay, loading, inverse_noise, observations, init, None if online else cells)
            if online:
                replay, replay_cov, _ = _walk(design, decay, loading, inverse_noise, observations, init, cells)
                np.testing.assert_array_equal(masks, cells)
                np.testing.assert_array_equal(replay_cov, cov)
                np.testing.assert_array_equal(replay, path)
                replay_error = max(replay_error, float(np.max(np.abs(replay - path))))
            for name, (readout, truth) in panels.items():
                error = np.mean((path[0] @ readout.T - truth) ** 2, axis=-1)
                mse[name][i, g, :, 0], mse[name][i, g, :, 1] = error[:, :EARLY].mean(axis=1), error.mean(axis=1)
                paired = np.sqrt(np.mean(((path[0] - path[1]) @ readout.T) ** 2, axis=-1))
                for w, trace in enumerate(paired):
                    first = z1._recover(trace)
                    onsets[name][i, g, w] = -1 if first is None else first
    return mse, onsets, replay_error


def _archive_error(events, mse, onsets, archived, keys) -> float:
    largest = 0.0
    for i, key in enumerate(keys):
        rows = archived[key]["event_scores"]
        old = {(r["condition"], r["first_frame"], r["gap_frames"]): r for r in rows}
        if len(rows) != len(old) or len(old) != len(events) * len(GAPS):
            raise ValueError("Frozen layout has incomplete or duplicate window–gap pairs")
        for g, gap in enumerate(GAPS):
            for w, e in enumerate(events):
                row = old[e.condition, e.first_frame, gap]
                expected = np.array([row["early_mse"], row["full_mse"]])
                np.testing.assert_allclose(mse[i, g, w], expected, rtol=0, atol=2e-10)
                assert onsets[i, g, w] == (-1 if row["recovery_frame"] is None else row["recovery_frame"])
                largest = max(largest, float(np.max(np.abs(expected - mse[i, g, w]))))
    return largest


def _preprocessing(spans: list, events: list, reserved: list) -> dict:
    # Public compute_percentiles.get_window: center radius 400; shift at recording boundaries.
    n, radius = data.TRACE_SHAPE[0], 400

    def overlaps(frame, interval):
        start = max(0, min(frame - radius, n - (2 * radius + 1)))
        stop = start + 2 * radius + 1
        return start < interval[1] and stop > interval[0]

    holdout, = [entry["frames"] for entry in reserved]
    train_overlap = {s["name"]: sum(overlaps(i, s["dev_test"]) for i in range(*s["train"])) for s in spans}
    return {"nominal_percentile_radius_frames": radius, "end_to_end_causal": False,
            "training_frames_with_potential_same_condition_dev_test_support": train_overlap,
            "training_frames_with_potential_reserved_support": sum(overlaps(i, holdout) for s in spans for i in range(*s["train"])),
            "scored_restore_frames_with_potential_reserved_support": sum(
                overlaps(e.first_frame + sweep.RESTORE_START + i, holdout) for e in events for i in range(FRAMES)),
            "reserved_trace_rows_read": 0}


def run(root: Path, segmentation: Path, probe_cache: Path, frozen: Path) -> dict:
    records = data.load_development(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    spans, reserved = contract["development_conditions"], contract["reserved_conditions"]
    ids = np.asarray(contract["channel_ids"])
    _, _, original_probe = z1._masks(z1._soma_x(segmentation, ids))
    eligible = ~original_probe
    mask_set, archived = _frozen(frozen, manifest, ids[original_probe], ids[eligible])
    center, scale, V, noise, z_train = z1._fit_chart(records)
    model = previous.fit_direct_ou(z_train, np.square(V).T @ noise, data.DT_S)
    decay = model.transition.diagonal()
    H, r = V[eligible], noise[eligible]
    white = H / np.sqrt(r[:, None])
    original_readout = V[original_probe]
    W = original_readout.T @ original_readout / len(original_readout)
    design = schedule.RecoveryDesign(decay, model.innovation, white, W)
    priors = previous._gap_covariances(model, white)
    started = time.perf_counter()
    plans = _plans(design, priors, mask_set)
    schedule_ids = {}
    for name, plan in plans.items():
        if not (np.all(np.diff(plan, axis=-1) > 0) and plan.min() >= 0 and plan.max() < len(H)
                and plan.shape[1:] == (len(GAPS), FRAMES, REFERENCE if name == "fixed_random_256" else BUDGET)):
            raise ValueError(f"Invalid matched recovery budget or candidate in {name}")
        masks, labels = np.unique(plan.reshape(-1, plan.shape[-1]), axis=0, return_inverse=True)
        schedule_ids[name] = {"mask_trace_ids": ids[eligible][masks].tolist(),
                              "mask_by_layout_gap_frame": labels.reshape(plan.shape[:-1]).tolist()}
    digest = _sha(schedule_ids, sort_keys=True)
    print(f"[Z1 active] layouts locked before development scoring: {digest} ({time.perf_counter()-started:.1f}s)", flush=True)
    events = previous._events(records, spans, center, scale, original_probe, z1._projection(V, noise, eligible), model)
    observations = np.stack([e.restored_y[:, eligible] for e in events])
    pairs = [(np.stack([e.after_gap[g][0] for e in events]), np.stack([e.after_gap[g][1] for e in events])) for g in GAPS]
    ref_mean, ref_cov = np.stack([e.no_gap[0] for e in events]), np.stack([e.no_gap[1] for e in events])
    np.testing.assert_allclose(ref_cov, np.broadcast_to(ref_cov[0], ref_cov.shape), atol=2e-10)
    states = []
    for (means, covs), P in zip(pairs, priors, strict=True):
        np.testing.assert_allclose(covs, np.broadcast_to(P, covs.shape), atol=2e-10)
        states.append((np.stack((means, ref_mean)), np.stack((covs[0], ref_cov[0]))))
    samples, panel_manifest = panel.load(probe_cache)
    if np.intersect1d(ids, panel_manifest["contract"]["trace_ids"]).size:
        raise ValueError("Independent panel overlaps the fitted observation chart")
    panels = {"target": (original_readout, np.stack([e.targets for e in events])),
              "independent": _readout(samples, spans, events, z_train)}
    cases = [e.condition for e in events]
    names, weight = stats.window_weights(cases)
    report, measurements, errors = {}, {}, {}
    # Exact one-frame all-candidate check on a small slice, not the production ranking code.
    sub = np.linspace(0, len(white) - 1, 12, dtype=int)
    small = schedule.RecoveryDesign(decay, model.innovation, white[sub], W)
    obj = previous.OUTraceObjective(decay, model.innovation, priors[-1:], W, 1)
    exact, _ = previous.select_nested(obj, white[sub], 4, len(sub))
    np.testing.assert_array_equal(small.greedy(priors[-1], 4), np.sort(exact))
    # Changing all measured values changes the actual filter path, not the online masks or covariance.
    perturbed_path, perturbed_cov, perturbed_masks = _walk(design, decay, H, 1 / r, 4.0 - observations, states[-1], None)
    plain_path, plain_cov, _ = _walk(design, decay, H, 1 / r, observations, states[-1], plans["online_riccati"][0, -1])
    np.testing.assert_array_equal(perturbed_masks, plans["online_riccati"][0, -1])
    np.testing.assert_array_equal(perturbed_cov, plain_cov)
    perturbation_effect = float(np.max(np.abs(perturbed_path - plain_path)))
    if perturbation_effect <= 1e-6:
        raise RuntimeError("Value perturbation failed to affect actual state predictions")
    for name, plan in plans.items():
        mse, onsets, replay_error = _score(design, decay, H, r, observations, states, panels, plan, online=name == "online_riccati")
        if name in ("fixed_random", "fixed_random_256", "fixed_riccati"):
            keys = ([("riccati", BUDGET, None)] if name == "fixed_riccati" else
                    [("uniform", plan.shape[-1], s) for s in previous.SEEDS])
            errors[name] = _archive_error(events, mse["target"], onsets["target"], archived, keys)
        if name == "online_riccati":
            errors["online_replay_max_state_difference"] = replay_error
        measurements[name] = mse, onsets
        risks = np.array([[design.task(P, cells, WEIGHTS) for P, cells in zip(priors, layout, strict=True)] for layout in plan]).mean(axis=0)
        layouts = [s for p in plan for s in p]
        report[name] = {"budget": plan.shape[-1], "n_layouts": len(plan),
                        "model_risk_by_gap": risks.tolist(), "model_mean_risk": float(risks.mean()),
                        "model_max_gap_risk": float(risks.max()),
                        "mean_switch_rate": float(np.mean([schedule.switch_rate(s) for s in layouts])),
                        "mean_unique_channels": float(np.mean([np.unique(s).size for s in layouts])),
                        "panels": {p: stats.summarize(mse[p], onsets[p], weight, EARLY) for p in panels}}
        for p in panels:
            report[name]["panels"][p]["event_mse"] = mse[p].tolist()
            report[name]["panels"][p]["event_recovery_frame"] = onsets[p].tolist()
    matched = report["scheduled_riccati"]["model_risk_by_gap"], report["online_riccati"]["model_risk_by_gap"]
    if any(a > b + 2e-10 for a, b in zip(*matched, strict=True)):
        raise RuntimeError("Exact scheduled step substitution increased a matched task risk")
    fixed, mean, robust = (report[key] for key in ("fixed_riccati", "shared_mean_riccati", "shared_risk_cost_riccati"))
    assert mean["model_mean_risk"] <= fixed["model_mean_risk"] + 2e-10

    def risk_cost(row):
        a = schedule.RISK_MEAN_WEIGHT
        return a * row["model_mean_risk"] + (1 - a) * row["model_max_gap_risk"] + schedule.SWITCH_WEIGHT * row["mean_switch_rate"]

    assert risk_cost(robust) <= risk_cost(fixed) + 2e-10
    low_mse, low_onsets = measurements["fixed_riccati"]
    high_mse, high_onsets = measurements["fixed_random_256"]
    paired = {p: stats.paired_diagnostics(low_mse[p][0], low_onsets[p][0], high_mse[p], high_onsets[p], GAPS, cases, EARLY)
              for p in panels}
    return {"schema": "magi_v2.z1_ou_active_recovery.v1", "development_only": True, "independent_animals": 1,
            "conditions": names.tolist(), "windows": [[e.condition, e.first_frame] for e in events], "gaps": GAPS,
            "reserved_conditions": reserved, "source_protocol_sha256": FROZEN_PROTOCOL,
            "source_layout_sha256": FROZEN_LAYOUTS, "schedule_sha256": digest, "schedules": schedule_ids,
            "independent_panel": panel_manifest, "target_probe_ids": ids[original_probe].tolist(),
            "preprocessing_audit": _preprocessing(spans, events, reserved),
            "audit": {"archive_or_replay_errors": errors, "small_exact_greedy_match": True,
                      "perturbed_value_max_latent_change": perturbation_effect,
                      "perturbation_mask_and_covariance_match": True},
            "strategies": report, "paired_half_budget": paired}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "segmentation", "probe-cache", "frozen", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.root, args.segmentation, args.probe_cache, args.frozen)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    for name, row in result["strategies"].items():
        print(f"[Z1 active] {name}: independent early/full {row['panels']['independent']['early_rmse']:.4f}/"
              f"{row['panels']['independent']['full_rmse']:.4f}", flush=True)


if __name__ == "__main__":
    main()
