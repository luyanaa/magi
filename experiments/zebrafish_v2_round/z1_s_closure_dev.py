"""Paired X-B availability replay on two fixed, previously used Palieri fish."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from decoder import sync_operator_selection as sos
from . import z1_p_preprocessing_causality as z1p, z1_s_fault_audit as audit, z1_x_budget_and_sync as zx
from .z1_s_closure_bounds import compare_path_bounds, composed_norms

FULL, MASKED, RAW = "full_history_ewma_offline", "masked_ewma", "raw_slow_drift"


def _hash_array(x: np.ndarray, dtype: str) -> str:
    return sha256(np.ascontiguousarray(x, dtype=dtype)).hexdigest()


def _load_fish(cache: Path, entry: dict, spec: dict, index: int) -> tuple:
    if entry["id"] != z1p.FISH[index] or entry["id"] != spec["fish"][index]:
        raise ValueError("Only the two frozen development animals are allowed")
    directory = cache / entry["id"]
    path = directory / "traces.h5"
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("Development trace paths must not redirect to another source")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != entry["traces_sha256"]:
        raise ValueError(f"Development trace digest mismatch for {entry['id']}")
    import hdf5plugin  # noqa: F401 registers the released trace codec
    import h5py

    fit_start, fit_end = spec["fit_frames"]
    nd, nu = spec["design_rois"], spec["score_only_rois"]
    seed = spec["seed_first_fish"] + index
    with h5py.File(path, "r") as f:
        ts = f["traces"]
        if ts.shape != (entry["rois"], spec["eval_frames"][1]) or ts.dtype != np.float32:
            raise ValueError("Unexpected development trace layout")
        eligible = z1p.filter_train_rois(ts[:, fit_start:fit_end].T, fit_end-fit_start)
        if len(eligible) < nd + nu:
            raise ValueError("Insufficient fit-only ROI support")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(eligible)
        design, probes = np.sort(perm[:nd]), np.sort(perm[nd:nd+nu])
        hold_task = np.zeros(nd, dtype=bool)
        hold_task[rng.permutation(nd)[:spec["task_only_rois"]]] = True
        kept = np.sort(np.r_[design, probes])
        raw = np.ascontiguousarray(ts[kept, :][np.searchsorted(kept, np.r_[design, probes])].T)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite input in frozen development panel")
    return raw, hold_task, {"traces_sha256": digest, "design_roi_ids": design.tolist(),
                            "task_only_roi_ids": design[hold_task].tolist(), "score_only_roi_ids": probes.tolist()}


def dense_ewma(raw: np.ndarray, starts: np.ndarray, weight: float, initial: np.ndarray | None = None) -> tuple:
    """Store only pre-window snapshots, not a full extra baseline history."""
    state = raw[0].astype(np.float64, copy=True) if initial is None else initial.copy()
    dense = np.empty(raw.shape, dtype=np.float64)
    snapshots = np.empty((len(starts), raw.shape[1]), dtype=np.float64)
    next_snapshot = 0
    for t, frame in enumerate(raw):
        if next_snapshot < len(starts) and t == starts[next_snapshot]:
            snapshots[next_snapshot] = state
            next_snapshot += 1
        if t or initial is not None:
            state *= 1.0 - weight
            state += weight * np.asarray(frame, dtype=np.float64)
        dense[t] = z1p._relative_fluorescence(frame, state)
    return dense, snapshots


@dataclass
class Reader:
    raw: np.ndarray  # (window, physical frame, eligible ROI)
    center: np.ndarray
    scale: np.ndarray
    weight: float
    baseline: np.ndarray | None = None

    def read(self, frame: int, ids: np.ndarray | slice) -> np.ndarray:
        y = self.raw[:, frame, ids]
        if self.baseline is not None:
            y = np.asarray(y, dtype=np.float64)
            old = self.baseline[:, ids]
            b = self.weight*y + (1.0-self.weight)*old
            self.baseline[:, ids] = b
            y = z1p._relative_fluorescence(y, b)
        return (y-self.center[ids])/self.scale[ids]

    def fork(self) -> Reader:
        return Reader(self.raw, self.center, self.scale, self.weight,
                      None if self.baseline is None else self.baseline.copy())


@dataclass(frozen=True)
class Model:
    ou: audit.OU
    stationary: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    readout: np.ndarray
    weight_task: np.ndarray
    compact: np.ndarray
    dense_loading: np.ndarray
    truth: np.ndarray


def _fit(proc: np.ndarray, prep: str, spec: dict, seed: int, task: np.ndarray, recovery: np.ndarray) -> Model:
    train = spec["fit_frames"][1]
    nd = spec["design_rois"]
    fit = z1p.fit_arm_chart_and_ou(proc[:train, :nd], prep, train, rank=spec["rank"],
                                   slow_rank=spec["slow_rank"], dt_s=spec["dt_s"], seed=seed)
    u_train = np.asarray(proc[:train, nd:], dtype=np.float64)
    u_center = u_train.mean(axis=0)
    u_scale = np.maximum(u_train.std(axis=0), 1e-6)
    ro = np.linalg.lstsq(fit["z_train"], (u_train-u_center)/u_scale, rcond=None)[0].T
    truth = (proc[recovery, nd:]-u_center)/u_scale
    v, noise, dyn = fit["V"], fit["noise"], fit["model"]
    projection = z1p._projection(v, noise, ~task)
    model = audit.OU(dyn.transition.diagonal(), dyn.innovation, v[~task], noise[~task])
    return Model(model, dyn.stationary, fit["center"][~task], fit["scale"][~task], ro,
                 v[task].T @ v[task] / np.count_nonzero(task),
                 projection.inverse_sd[:,None] * projection.orthogonal, projection.loading, truth)


@dataclass(frozen=True)
class Prefix:
    means: np.ndarray
    covariances: np.ndarray
    receiver: Reader
    reference: Reader


def prepare(model: Model, recv: Reader, ref: Reader, warm: int, gap: int) -> Prefix:
    """Rebuild through raw entry; receiver misses the entire blackout."""
    recv, ref = recv.fork(), ref.fork()
    ou = model.ou
    H = model.dense_loading
    info = H.T @ H
    p = model.stationary
    mr = np.zeros((len(ref.raw), len(ou.decay)))
    mg = np.zeros_like(mr)
    for t in range(warm+gap):
        p, _ = ou.update(p, info)
        K = p @ H.T
        mr *= ou.decay
        mr += (ref.read(t, slice(None)) @ model.compact - mr @ H.T) @ K.T
        if t < warm:
            mg *= ou.decay
            mg += (recv.read(t, slice(None)) @ model.compact - mg @ H.T) @ K.T
        if t == warm-1:
            pg = p
    steps = ou.decay**gap
    scale = steps[:,None]*steps
    pg = scale*pg + (1.0-scale)*model.stationary
    return Prefix(np.stack((steps*mg, mr)), np.stack((pg, p)), recv, ref)


def _plans(model: Model, covs: np.ndarray, spec: dict, p: dict) -> dict:
    ou = model.ou
    gaps = spec["design_gaps_frames"]
    pre = spec["warm_frames"] + spec["gap_frames"]
    early, frames, budget = spec["early_frames"], spec["restore_frames"], spec["budget"]
    W = model.weight_task
    dense = ou.white.T @ ou.white
    at = {pre-g: g for g in gaps}
    priors = {}
    for t, P in enumerate(z1p.posterior_path(ou.scale, ou.noise, model.stationary, dense, pre), 1):
        if t in at:
            gap = at[t]
            rho = ou.decay**gap
            var = rho[:,None]*rho
            priors[gap] = var*P + (1.0-var)*model.stationary
    by_gap = np.stack([priors[g] for g in gaps])
    pg, pr = by_gap[-1], P
    np.testing.assert_allclose(covs, np.stack((pg, pr)), atol=1e-10, rtol=1e-10)
    design = z1p.RecoveryDesign(ou.decay, ou.noise, ou.white, W)
    weights = np.r_[np.full(early, 0.5/early), np.full(frames-early, 0.5/(frames-early))]
    objective = z1p.OUTraceObjective(ou.decay, ou.noise, by_gap, W, early)
    cells = np.sort(z1p.select_nested(objective, ou.white, budget, z1p.SHORTLIST)[0])
    greedy = [design.rollout(P, frames, budget) for P in by_gap]
    menu = np.stack([np.broadcast_to(cells, (frames,budget)), *greedy])
    scheduled = z1p.optimize(design, by_gap[-1:], greedy[-1], menu, weights)
    args = (ou.decay, ou.noise, ou.white, W, pg, pr)
    sched = {key: sos.rollout_policy_schedule(*args, frames, budget, mode=key)
             for key in ("est", "sync_op", "sync_worst")}
    fixed = [np.broadcast_to(sos.select_static_mask(*args, early, budget, mode=key, shortlist=p["static_shortlist"]), (frames,budget))
             for key in ("est", "sync_op")]
    joint = sos.rollout_policy_schedule(*args, frames, budget, mode="joint", alpha=p["joint_alpha"])
    pareto = sos.optimize_pareto_schedule(*args, sched["sync_op"], np.stack([*fixed, *sched.values()]), weights,
                                         alpha=p["joint_alpha"], switch_weight=p["pareto_switch_weight"],
                                         max_sweeps=p["pareto_max_sweeps"])
    random = {seed: np.sort(np.random.default_rng(seed).permutation(len(ou.loading))[:frames*budget].reshape(frames,budget), axis=1)
              for seed in z1p.RANDOM_SEEDS}
    return {"scheduled_riccati": {None: scheduled}, "rotating_random": random,
            "sched_joint_a0.50": {None: joint}, "pareto_a0.50_sw0.05": {None: pareto}}


@dataclass(frozen=True)
class Replay:
    estimates: np.ndarray
    difference: np.ndarray
    received: np.ndarray
    gain: np.ndarray
    prep: np.ndarray
    primitive: np.ndarray
    residual: float


def play(model: Model, prefix: Prefix, packets: tuple, pre: int) -> Replay:
    ou = model.ou
    recv, ref = prefix.receiver.fork(), prefix.reference.fork()
    mg, mr = prefix.means
    delta = mg-mr
    n, d = mg.shape
    shape = len(packets), n, d
    estimates, diff, gain, prep = (np.empty(shape) for _ in range(4))
    received = np.full((len(packets), n, len(packets[0].cells)), np.nan)
    primitive = np.zeros((n, len(packets), 2))
    resid = 0.0
    for t, packet in enumerate(packets):
        yr = ref.read(pre+t, packet.cells)
        pred_r = mr*ou.decay
        nu = yr-pred_r @ packet.H_r.T
        mr = pred_r + nu @ packet.K_r.T
        mg = mg*ou.decay
        gain[t] = nu @ packet.delta_gain.T
        primitive[:,t,0] = np.linalg.norm(nu, axis=1)
        if packet.delivered:
            yg = recv.read(pre+t, packet.cells)
            received[t] = yg
            dy = yg-yr
            prep[t] = dy @ packet.K_g.T
            primitive[:,t,1] = np.linalg.norm(dy, axis=1)
            mg += (yg-mg @ packet.H_g.T) @ packet.K_g.T
        else:
            prep[t] = 0.0
        estimates[t] = mg
        delta_next = mg-mr
        resid = max(resid, float(np.max(np.abs(delta_next-(delta @ packet.phi.T+gain[t]+prep[t])))))
        diff[t] = delta_next
        delta = delta_next
    return Replay(estimates, diff, received, gain, prep, primitive, resid)


@dataclass(frozen=True)
class Score:
    gram: np.ndarray
    truth_by_readout: np.ndarray  # (frame, window, state)
    truth_squared: np.ndarray

    def squared(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.gram * x).sum(axis=-1)


def score_setup(model: Model) -> Score:
    ro = model.readout
    n = len(ro)
    truth = model.truth.swapaxes(0,1)
    return Score(ro.T @ ro/n, truth @ ro/n, np.mean(truth**2, axis=-1))


def _metrics(data: Replay, score: Score, spec: dict) -> tuple[dict, np.ndarray]:
    early, dt = spec["early_frames"], spec["dt_s"]
    mse = score.squared(data.estimates) - 2*(data.estimates*score.truth_by_readout).sum(axis=-1) + score.truth_squared
    sync = score.squared(data.difference)
    if mse.min() < -1e-10 or sync.min() < -1e-10:
        raise AssertionError("Negative probe energy")
    path_sq = np.maximum(sync, 0.0)
    paired = np.sqrt(path_sq.T)
    hits = [z1p.recover_onset(rms, spec["recovery_rms"], spec["recovery_streak"]) for rms in paired]
    by_window = dt*path_sq.sum(axis=0)
    return {"early_mse": float(mse[:early].mean()), "full_mse": float(mse.mean()),
            "j_sync": float(by_window.mean()), "j_sync_early": float(dt*path_sq[:early].sum(axis=0).mean()),
            "gain_injection": float(dt*score.squared(data.gain).sum(axis=0).mean()),
            "preprocessing_injection": float(dt*score.squared(data.prep).sum(axis=0).mean()),
            "fast_recovery_rate": float(np.mean([onset is not None and onset < early for onset in hits])),
            "recursion_max_abs": data.residual}, by_window


def _norm_audit(data: Replay, prefix: Prefix, totals: np.ndarray, norms, tol: float) -> dict:
    d0 = np.linalg.norm(prefix.means[0]-prefix.means[1], axis=1)
    rt, terminal = np.sqrt(totals), np.linalg.norm(data.difference[-1], axis=1)
    old, new, ot, nt = compare_path_bounds(norms, d0, data.primitive, rt, terminal, tol)
    return {"windows": len(rt), "peak_actual_root_j": float(rt.max()), "old_root_j_bound_max": float(old.max()),
            "composed_root_j_bound_max": float(new.max()), "old_terminal_bound_max": float(ot.max()),
            "composed_terminal_bound_max": float(nt.max())}


def _covariances(ou: audit.OU, prefix: Prefix, packets: tuple) -> np.ndarray:
    p = prefix.covariances[0]
    trajectory = []
    for op in packets:
        if op.delivered:
            u = ou.white[op.cells]
            p, _ = ou.update(p, u.T @ u)
        else:
            p = ou.scale*p + ou.noise
        trajectory.append(p)
    return np.stack(trajectory)


def _hidden(plan: np.ndarray, arrivals: np.ndarray, total: int, channels: int, warm: int, pre: int) -> np.ndarray:
    hidden = np.ones((total, channels), dtype=bool)
    hidden[:warm] = False
    for i in np.flatnonzero(arrivals):
        hidden[pre+i, plan[i]] = False
    return hidden


def _isolation(model: Model, raw: np.ndarray, baseline: np.ndarray | None, weight: float, plan: np.ndarray,
               arrivals: np.ndarray, warm: int, gap: int) -> dict:
    pre = warm+gap
    hidden = _hidden(plan, arrivals, raw.shape[1], raw.shape[2], warm, pre)
    def run(receive):
        r = Reader(receive, model.center, model.scale, weight, baseline)
        q = Reader(raw, model.center, model.scale, weight, baseline)
        state = prepare(model, r, q, warm, gap)
        ops = audit._operators(model.ou, model.ou, *state.covariances, plan, arrivals, False)
        return play(model, state, ops, pre), np.stack([p.cells for p in ops]), _covariances(model.ou, state, ops)

    base, use, cov = run(raw)
    finite = raw.copy()
    finite[:,hidden] += 100_000.0
    bad = raw.copy()
    bad[:,hidden] = np.nan
    for x in (bad, finite):
        changed, commands, posterior = run(x)
        for a,b in ((base.estimates,changed.estimates), (base.difference,changed.difference),
                    (base.received,changed.received), (use,commands), (cov,posterior)):
            np.testing.assert_array_equal(a,b)
    t = np.flatnonzero(arrivals)[0]
    shown = raw.copy()
    shown[0,pre+t,plan[t,0]] += 100_000.0
    affected, _, _ = run(shown)
    if np.array_equal(affected.received, base.received, equal_nan=True) or np.array_equal(affected.estimates, base.estimates):
        raise AssertionError("Mask audit failed to detect a changed delivered packet")
    historical_response = None
    if baseline is not None:
        delta_dense, _ = dense_ewma(finite[0], np.empty(0,dtype=int), weight, baseline[0])
        base_dense, _ = dense_ewma(raw[0], np.empty(0,dtype=int), weight, baseline[0])
        ti = np.flatnonzero(arrivals)
        historical_response = float(np.max(np.abs((delta_dense-base_dense)[pre+ti[:,None],plan[ti]])))
        if historical_response <= 0:
            raise AssertionError("Offline EWMA sensitivity control failed")
    return {"invariance_passes": 2, "positive_control_pass": True, "changed_hidden_raw_values": int(hidden.sum()),
            "offline_ewma_delivered_relative_fluorescence_delta_max": historical_response}


def _summaries(cases: list[dict], policies: list[str]) -> dict:
    out = {}
    for name in policies:
        by_policy = out[name] = {}
        for kind in ("nominal", "stress"):
            selected = [c for c in cases if c["policy"] == name and bool(c["drop_slots"]) == (kind == "stress")]
            keys = selected[0]["arms"][FULL]
            arms = {arm: {key: float((np.max if key == "recursion_max_abs" else np.mean)([r["arms"][arm][key] for r in selected]))
                          for key in keys} for arm in (FULL, MASKED, RAW)}
            for values in arms.values():
                for label in ("early", "full"):
                    values[f"{label}_rmse"] = float(np.sqrt(values[f"{label}_mse"]))
            effect = {key: arms[MASKED][key]-arms[FULL][key] for key in arms[FULL] if key != "recursion_max_abs"}
            relative = {key: value/arms[FULL][key] if arms[FULL][key] else None for key,value in effect.items()}
            by_policy[kind] = {"cases": len(selected), "arms": arms, "masked_minus_full": effect,
                               "masked_minus_full_relative": relative,
                               "switch_rate": float(np.mean([c["switch_rate"] for c in selected]))}
    return out


def run_fish(cache: Path, entry: dict, spec: dict, index: int, fault: dict, tol: float) -> dict:
    raw, task, audit_input = _load_fish(cache, entry, spec, index)
    warm, gap, frames = spec["warm_frames"], spec["gap_frames"], spec["restore_frames"]
    pre, nd = warm+gap, spec["design_rois"]
    window = pre+frames
    start, stop = spec["eval_frames"]
    starts = np.arange(start, stop-window+1, window)
    if len(starts) != spec["window_count_per_fish"]:
        raise AssertionError("Development window count changed")
    win = starts[:,None]+np.arange(window)
    score_frames = win[:,pre:]
    weight = z1p._ewma_weight(spec["dt_s"], spec["tau_s"])
    dense, snapshots = dense_ewma(raw, starts, weight)
    seed = spec["seed_first_fish"]+index
    ewma = _fit(dense, "causal_ewma", spec, seed, task, score_frames)
    raw_model = _fit(raw, RAW, spec, seed, task, score_frames)
    eligible = np.flatnonzero(~task)
    raw_window = raw[win[:,:,None], eligible]
    full_window = dense[win[:,:,None], eligible]
    del raw, dense
    baseline = snapshots[:,eligible]
    setups = {FULL: (ewma, Reader(full_window, ewma.center, ewma.scale, 0.0)),
              MASKED: (ewma, Reader(raw_window, ewma.center, ewma.scale, weight, baseline)),
              RAW: (raw_model, Reader(raw_window, raw_model.center, raw_model.scale, 0.0))}
    prefixes = {arm: prepare(m, reader, reader, warm, gap) for arm,(m,reader) in setups.items()}
    np.testing.assert_allclose(prefixes[MASKED].means, prefixes[FULL].means, atol=tol, rtol=0)
    np.testing.assert_array_equal(prefixes[MASKED].covariances, prefixes[FULL].covariances)
    plans = _plans(ewma, prefixes[FULL].covariances, spec, fault["policy_parameters"])
    if list(plans) != spec["policies"]:
        raise AssertionError("Development policy roster changed")
    settings = fault["fault_set"]
    drops = ((), *combinations(range(settings["prefix_slots"]), settings["drop_slots_per_stress_profile"]))
    checks = {}
    for arm in (MASKED, RAW):
        m, reader = setups[arm]
        i = spec["isolation_audit"]["window_index"]
        plan = plans[spec["isolation_audit"]["policy"]][None]
        checks[arm] = [{"drop_slots": slots, **_isolation(m, reader.raw[i:i+1],
                                  None if reader.baseline is None else reader.baseline[i:i+1], reader.weight, plan,
                                  zx.build_arrivals(frames, settings["frames_per_slot"], tuple(slots)), warm, gap)}
                       for slots in spec["isolation_audit"]["drop_slots"]]
    scores = {FULL: score_setup(ewma), RAW: score_setup(raw_model)}
    scores[MASKED] = scores[FULL]
    cases, real_bounds = [], []
    diag = spec["descriptive_real_bound"]
    for policy, variants in plans.items():
        for schedule_seed, plan in variants.items():
            switch = float(sum(sos._switched(a,b) for a,b in zip(plan[:-1],plan[1:]))/plan[1:].size)
            for slots in drops:
                arrivals = zx.build_arrivals(frames, settings["frames_per_slot"], slots)
                packets = {arm: audit._operators(m.ou, m.ou, *prefixes[arm].covariances, plan, arrivals, False)
                           for arm,m in ((FULL,ewma),(RAW,raw_model))}
                packets[MASKED] = packets[FULL]
                row, row_bounds, by_model = {}, {}, {}
                for arm,(model,_) in setups.items():
                    ops = packets[arm]
                    detail = play(model, prefixes[arm], ops, pre)
                    metrics, per_window = _metrics(detail, scores[arm], spec)
                    if detail.residual > tol or not np.isfinite(list(metrics.values())).all():
                        raise AssertionError("A development replay failed finite three-term recursion")
                    if arm != MASKED and metrics["preprocessing_injection"] != 0.0:
                        raise AssertionError("Preprocessing divergence in a shared-input comparator")
                    row[arm] = metrics
                    if policy == diag["policy"] and list(slots) in diag["drop_slots"]:
                        key = RAW if arm == RAW else FULL
                        if key not in by_model:
                            by_model[key] = composed_norms(np.stack([op.phi for op in ops]),
                                                          model.readout/np.sqrt(len(model.readout)), spec["dt_s"],
                                                          tuple((op.delta_gain,op.K_g) for op in ops))
                        row_bounds[arm] = _norm_audit(detail, prefixes[arm], per_window, by_model[key], tol)
                cases.append({"policy": policy, "seed": schedule_seed, "drop_slots": list(slots), "switch_rate": switch, "arms": row})
                if row_bounds:
                    real_bounds.append({"drop_slots": list(slots), "arms": row_bounds})
    summary = _summaries(cases, spec["policies"])
    primary = summary["sched_joint_a0.50"]["nominal"]["arms"][MASKED]
    baseline_result = summary["scheduled_riccati"]["nominal"]["arms"][MASKED]
    return {"input": audit_input, "window_starts_frame": starts.tolist(), "isolation": checks,
            "plan_sha256": {policy: [{"seed": s,"sha256": _hash_array(plan,"<i8")} for s,plan in variants.items()]
                            for policy,variants in plans.items()},
            "cases": cases, "summary": summary, "joint_diagnostic_realized_bounds": real_bounds,
            "masked_nominal_joint_retained_vs_scheduled": all(primary[k]<baseline_result[k] for k in ("early_rmse","j_sync"))}


def run(cache: Path, spec: dict, data: dict, fault: dict, tol: float) -> dict:
    fish = {}
    for index, entry in enumerate(data["data"]["fish"]):
        if entry["id"] not in spec["fish"] or index >= len(spec["fish"]):
            raise ValueError("Development data pin changed")
        fish[entry["id"]] = run_fish(cache, entry, spec, index, fault, tol)
        print(f"[Z1-S closure] completed {entry['id']}", flush=True)
    expected_cases = (len(spec["policies"])-1+len(z1p.RANDOM_SEEDS)) * (1+len(zx.TWO_SEC_SLOTS))
    if set(fish) != set(spec["fish"]) or any(len(f["cases"]) != expected_cases for f in fish.values()):
        raise AssertionError("Development cohort replay incomplete")
    checks = [test for f in fish.values() for rows in f["isolation"].values() for test in rows]
    retained = all(f["masked_nominal_joint_retained_vs_scheduled"] for f in fish.values())
    return {"acceptance": {"pass": True, "fish": len(fish), "cases_per_fish": expected_cases,
                           "windows_per_fish": spec["window_count_per_fish"],
                           "raw_hidden_invariance_checks": sum(r["invariance_passes"] for r in checks),
                           "delivered_positive_controls": sum(r["positive_control_pass"] for r in checks),
                           "masked_nominal_joint_retained_on_both_fish_vs_scheduled": retained}, "fish": fish}
