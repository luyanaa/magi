"""Evaluate the pre-score Z1-S synthetic fault lock; never load animal data."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from decoder import sync_operator_selection as sos
from . import z1_p_preprocessing_causality as z1p, z1_x_budget_and_sync as zx
from .z1_p3_mask_causality import _ROIReader


PROTOCOL = Path(__file__).resolve().parents[2] / "results/magi_v2/z1_s_fault_audit_v1_protocol.json"
PROTOCOL_SHA256 = "c1e27d0569dd1ea93105e3b0525fdf7f611278646696a5cb450bd86f50796479"
PROTOCOL_COMMIT = "ef8852d9dde7ff117dfb50e85edde3e297ce5277"


@dataclass(frozen=True)
class OU:
    decay: np.ndarray
    noise: np.ndarray
    loading: np.ndarray
    observation_var: np.ndarray

    @cached_property
    def scale(self) -> np.ndarray:
        return self.decay[:, None] * self.decay

    @cached_property
    def white(self) -> np.ndarray:
        return self.loading / np.sqrt(self.observation_var[:, None])

    @cached_property
    def weighted(self) -> np.ndarray:
        return self.loading / self.observation_var[:, None]

    @cached_property
    def eye(self) -> np.ndarray:
        return np.eye(len(self.decay))

    def update(self, P: np.ndarray, info: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        post, comp, _ = sos._kalman_step(self.scale, self.noise, P, info, self.eye)
        return post, comp


@dataclass(frozen=True)
class Initial:
    mean: np.ndarray
    covariance: np.ndarray
    readers: tuple[_ROIReader, ...]

    def fork_readers(self) -> tuple[_ROIReader, ...]:
        return tuple(replace(r, baseline=None if r.baseline is None else r.baseline.copy()) for r in self.readers)


def _synthetic(protocol: dict) -> tuple[OU, np.ndarray, np.ndarray]:
    world = protocol["synthetic_world"]
    dt = protocol["dt_s"]
    rng = np.random.default_rng(world["system_seed"])
    d, c = world["state_dim"], world["roi_count"]
    decay = np.exp(-dt / np.asarray(world["taus_s"]))
    stationary = np.asarray(world["stationary_variances"])
    q_std = np.sqrt(stationary * (1.0 - decay**2))
    H = np.zeros((c, d))
    H[:128, :4] = rng.normal(0, 0.45, (128, 4))
    H[128:240, 4:] = rng.normal(0, 0.30, (112, 4))
    H[240:, 4:7] = rng.normal(0, 0.12, (16, 3))
    H[240:, 7] = rng.uniform(0.45, 0.65, 16)
    obs_var = np.repeat(world["observation_variance_by_bank"], 128)

    frames = protocol["warm_frames"] + max(protocol["design_gaps_frames"]) + protocol["restore_frames"]
    n = world["trajectories"]
    raw = np.empty((n, frames, c))
    rng = np.random.default_rng(world["trajectory_seed"])
    half_width = np.sqrt(3)
    x = rng.uniform(-half_width, half_width, (n, d)) * np.sqrt(stationary)
    obs_std = np.sqrt(obs_var)
    offset = world["raw_offset"]
    for t in range(frames):
        x = decay * x + q_std * rng.uniform(-half_width, half_width, (n, d))
        raw[:, t] = offset + x @ H.T + obs_std * rng.uniform(-half_width, half_width, (n, c))
    return OU(decay, np.diag(q_std**2), H, obs_var), stationary, raw


def _plans(protocol: dict, model: OU, stationary: np.ndarray) -> dict:
    p = protocol["policy_parameters"]
    world = protocol["synthetic_world"]
    gaps, frames, early = protocol["design_gaps_frames"], protocol["restore_frames"], protocol["early_frames"]
    budget = world["budget"]
    prefix = protocol["warm_frames"] + max(gaps)
    gap_at = {prefix - g: g for g in gaps}
    dense_info = model.white.T @ model.white
    priors = {}
    for t, post in enumerate(z1p.posterior_path(model.scale, model.noise, np.diag(stationary), dense_info, prefix), 1):
        if t in gap_at:
            gap = gap_at[t]
            decay = model.decay**gap
            scale = decay[:, None] * decay
            priors[gap] = scale * post + np.diag(stationary * (1.0 - decay**2))
    priors = np.stack([priors[g] for g in gaps])
    P_g, P_r = priors[-1], post
    W = model.eye / len(model.decay)
    design = z1p.RecoveryDesign(model.decay, model.noise, model.white, W)
    weights = np.r_[np.full(early, 0.5 / early), np.full(frames - early, 0.5 / (frames - early))]
    objective = z1p.OUTraceObjective(model.decay, model.noise, priors, W, early)
    fixed_cells = z1p.select_nested(objective, model.white, budget, p["static_shortlist"])[0]
    greedy = [design.rollout(prior, frames, budget) for prior in priors]
    master_menu = np.stack([np.broadcast_to(np.sort(fixed_cells), (frames, budget)), *greedy])
    scheduled = z1p.optimize(design, priors[-1:], greedy[-1], master_menu, weights)

    args = (model.decay, model.noise, model.white, W, P_g, P_r)
    op = sos.rollout_policy_schedule(*args, frames, budget, mode="sync_op")
    joint = sos.rollout_policy_schedule(*args, frames, budget, mode="joint", alpha=p["joint_alpha"])
    fixed = [np.broadcast_to(sos.select_static_mask(*args, early, budget, mode=mode, shortlist=p["static_shortlist"]),
                             (frames, budget)) for mode in ("est", "sync_op")]
    est = sos.rollout_policy_schedule(*args, frames, budget, mode="est")
    worst = sos.rollout_policy_schedule(*args, frames, budget, mode="sync_worst")
    pareto = sos.optimize_pareto_schedule(
        *args, op, np.stack([*fixed, est, op, worst]), weights,
        alpha=p["joint_alpha"], switch_weight=p["pareto_switch_weight"], max_sweeps=p["pareto_max_sweeps"],
    )
    c = len(model.loading)
    return {
        "fixed_random": {
            s: np.broadcast_to(np.sort(np.random.default_rng(s).permutation(c)[:budget]), (frames, budget))
            for s in p["random_seeds"]
        },
        "rotating_random": {
            s: np.sort(np.random.default_rng(s + 1000).permutation(c)[:frames*budget].reshape(frames, budget), axis=1)
            for s in p["random_seeds"]
        },
        "scheduled_riccati": {None: scheduled}, "scheduled_ack_cursor": {None: scheduled},
        "sched_sync_op": {None: op}, "sched_joint_a0.50": {None: joint}, "pareto_a0.50_sw0.05": {None: pareto},
    }


def _read(readers: tuple[_ROIReader, ...], t: int, cells: np.ndarray | slice) -> np.ndarray:
    return np.stack([r.read(t, cells) for r in readers])


def _warm(raw: np.ndarray, model: OU, stationary: np.ndarray, dense: int, prefix: int,
          masked: bool, offset: float, dt: float) -> Initial:
    c, d = model.loading.shape
    center = np.full(c, 0.0 if masked else offset)
    scale = np.full(c, 1.0 / offset if masked else 1.0)
    eta = z1p._ewma_weight(dt, z1p.EWMA_TAU_S) if masked else 0.0
    readers = tuple(_ROIReader(x, center, scale, np.full(c, offset) if masked else None, eta) for x in raw)
    mean, P = np.zeros((len(raw), d)), np.diag(stationary)
    info = model.white.T @ model.white
    for t in range(dense):
        P, _ = model.update(P, info)
        pred = mean * model.decay
        mean = pred + (_read(readers, t, slice(None)) - pred @ model.loading.T) @ model.weighted @ P
    gap_frames = prefix - dense
    for _ in range(gap_frames):
        P = model.scale * P + model.noise
    return Initial(mean * model.decay**gap_frames, P, readers)


@dataclass(frozen=True)
class Packet:
    cells: np.ndarray
    delivered: bool
    H_g: np.ndarray
    H_r: np.ndarray
    K_g: np.ndarray
    K_r: np.ndarray
    phi: np.ndarray
    delta_gain: np.ndarray
    model_forcing: np.ndarray

    @cached_property
    def forcing_operator_norms(self) -> np.ndarray:
        return np.array([np.linalg.norm(m, ord=2) for m in (self.delta_gain, self.K_g, self.model_forcing)])


def _operators(g: OU, r: OU, P_g: np.ndarray, P_r: np.ndarray, plan: np.ndarray,
               arrivals: np.ndarray, ack: bool) -> tuple[Packet, ...]:
    used = plan[np.r_[0, np.cumsum(arrivals[:-1])]] if ack else plan
    out = []
    for cells, delivered in zip(used, arrivals, strict=True):
        H_g, H_r = g.loading[cells], r.loading[cells]
        U = r.white[cells]
        P_r, _ = r.update(P_r, U.T @ U)
        K_r = P_r @ r.weighted[cells].T
        if delivered:
            U = g.white[cells]
            P_g, comp = g.update(P_g, U.T @ U)
            K_g = P_g @ g.weighted[cells].T
        else:
            P_g = g.scale * P_g + g.noise
            comp, K_g = g.eye, np.zeros_like(K_r)
        # This matrix acts on the previous reference mean (known drives are zero).
        mismatch = comp * (g.decay - r.decay) - (K_g @ (H_g - H_r)) * r.decay
        out.append(Packet(cells, bool(delivered), H_g, H_r, K_g, K_r, comp * g.decay, K_g - K_r, mismatch))
    return tuple(out)


@dataclass(frozen=True)
class Envelope:
    beta: float
    tail: float
    terminal: np.ndarray  # Norm of Gamma(T,s), including s=0 and the empty product.
    energy: np.ndarray    # Norm of time-stacked weighted Gamma(t,s), t>=max(1,s).


def _envelope(phis: np.ndarray, readout: np.ndarray, dt: float, L: int) -> Envelope:
    frames, d, _ = phis.shape
    eye = np.eye(d)
    products = np.empty((frames + 1, d, d))
    gram = np.zeros_like(products)
    products[0] = eye
    beta, tail = 0.0, 1.0
    for t, phi in enumerate(phis, 1):
        products[:t] = phi @ products[:t]
        products[t] = eye
        z = readout @ products[:t+1]
        gram[:t+1] += dt * (z.swapaxes(-1, -2) @ z)
        if t >= L:
            beta = max(beta, float(np.linalg.norm(products[t-L], ord=2)))
        tail = max(tail, float(np.linalg.norm(products[max(0, t-L+1):t+1], ord=2, axis=(-2, -1)).max()))
    terminal = np.linalg.norm(products, ord=2, axis=(-2, -1))
    energy = np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(gram)[:, -1]))
    return Envelope(beta, tail, terminal, energy)


def _replay(g: OU, r: OU, start_g: Initial, start_r: Initial, operators: tuple[Packet, ...],
            env: Envelope, caps: dict, masked: bool, prefix: int, dt: float) -> dict:
    names = ("reference_innovation", "delivered_preprocessing_difference", "previous_reference_state")
    limits = np.array([caps[key] for key in names])
    if not masked:
        limits[1] = 0.0  # Same raw record and fixed common scale.
    readers_g, readers_r = start_g.fork_readers(), start_r.fork_readers()
    m_g, m_r = start_g.mean, start_r.mean
    d0 = np.linalg.norm(m_g - m_r, axis=1)
    max_inputs = np.zeros((len(d0), 3))
    forcing = np.empty((len(operators), len(d0), 3))
    forcing_caps = np.stack([op.forcing_operator_norms for op in operators]) * limits
    energy = np.zeros(len(d0))
    residual = 0.0
    for t, op in enumerate(operators):
        y_r = _read(readers_r, prefix+t, op.cells)
        pred_g, pred_r = m_g * g.decay, m_r * r.decay
        nu = y_r - pred_r @ op.H_r.T
        next_r = pred_r + nu @ op.K_r.T
        gain, mismatch = nu @ op.delta_gain.T, m_r @ op.model_forcing.T
        if op.delivered:
            y_g = _read(readers_g, prefix+t, op.cells)
            delta_y = y_g - y_r
            prep = delta_y @ op.K_g.T
            prep_input = np.linalg.norm(delta_y, axis=1)
            next_g = pred_g + (y_g - pred_g @ op.H_g.T) @ op.K_g.T
        else:
            prep, prep_input, next_g = 0.0, 0.0, pred_g
        d = next_g - next_r
        expected = (m_g - m_r) @ op.phi.T + gain + prep + mismatch
        residual = max(residual, float(np.max(np.abs(d - expected))))
        energy += dt * np.mean(d**2, axis=1)
        forcing[t, :, 0] = np.linalg.norm(gain, axis=1)
        forcing[t, :, 1] = np.linalg.norm(prep, axis=1) if op.delivered else 0.0
        forcing[t, :, 2] = np.linalg.norm(mismatch, axis=1)
        max_inputs[:, 0] = np.maximum(max_inputs[:, 0], np.linalg.norm(nu, axis=1))
        max_inputs[:, 1] = np.maximum(max_inputs[:, 1], prep_input)
        max_inputs[:, 2] = np.maximum(max_inputs[:, 2], np.linalg.norm(m_r, axis=1))
        m_g, m_r = next_g, next_r
    if residual > 1e-10:
        raise AssertionError(f"Synchronization recurrence residual {residual}")

    delta_cap = caps["initial_difference"]
    in_cap = (d0 <= delta_cap) & np.all(max_inputs <= limits, axis=1)
    l2 = np.sqrt(energy)
    terminal = np.linalg.norm(m_g - m_r, axis=1)
    actual_forcing = forcing.sum(axis=2)
    bounded_forcing = forcing_caps.sum(axis=1)
    final_envelope = env.terminal[0]*delta_cap + env.terminal[1:] @ bounded_forcing
    energy_envelope = env.energy[0]*delta_cap + env.energy[1:] @ bounded_forcing
    np.testing.assert_array_less(terminal, env.terminal[0]*d0 + env.terminal[1:] @ actual_forcing + 1e-10)
    np.testing.assert_array_less(l2, env.energy[0]*d0 + env.energy[1:] @ actual_forcing + 1e-10)
    np.testing.assert_array_less(terminal[in_cap], final_envelope + 1e-10)
    np.testing.assert_array_less(l2[in_cap], energy_envelope + 1e-10)
    return {
        "trajectories": len(l2), "within_conditional_caps": int(in_cap.sum()),
        "beta_block_l2": env.beta, "tail_l2": env.tail, "terminal_product_l2": env.terminal[0],
        "root_mean_empirical_J": np.sqrt(energy.mean()), "peak_root_empirical_J": l2.max(),
        "peak_terminal_error_l2": terminal.max(), "conditional_root_J_bound": energy_envelope,
        "conditional_terminal_bound_l2": final_envelope, "recursion_residual_max": residual,
        "initial_difference_l2_max": d0.max(),
        **{f"{k}_l2_max": val for k, val in zip(names, max_inputs.max(axis=0), strict=True)},
        **{f"{k}_forcing_l2_max": val for k, val in zip(("gain", "prep", "model"), forcing.max(axis=(0, 1)), strict=True)},
        **{f"{k}_forcing_cap_l2_max": val for k, val in zip(("gain", "prep", "model"), forcing_caps.max(axis=0), strict=True)},
    }


def _record(bucket: dict, row: dict, slots: tuple[int, ...], seed: int | None) -> None:
    bucket["replays"] += 1
    bucket["trajectories"] += row["trajectories"]
    bucket["within_conditional_caps"] += row["within_conditional_caps"]
    for key, val in row.items():
        if key in ("trajectories", "within_conditional_caps"):
            continue
        if key not in bucket["maxima"] or val > bucket["maxima"][key]["value"]:
            bucket["maxima"][key] = {"value": float(val), "drop_slots": list(slots), "seed": seed}


def run_audit(protocol: dict) -> dict:
    model, stationary, raw = _synthetic(protocol)
    plans = _plans(protocol, model, stationary)
    assert set(plans) == set(protocol["policies"])
    fault = protocol["fault_set"]
    slots_list = ((), *combinations(range(fault["prefix_slots"]), fault["drop_slots_per_stress_profile"]))
    frames_per_slot, frames = fault["frames_per_slot"], protocol["restore_frames"]
    arrivals = [zx.build_arrivals(frames, frames_per_slot, slots) for slots in slots_list]
    warm = protocol["warm_frames"]
    prefix = warm + max(protocol["design_gaps_frames"])
    dt, L = protocol["dt_s"], protocol["block_frames"]
    offset = protocol["synthetic_world"]["raw_offset"]
    model_settings = protocol["arms"]
    model_variants = {
        "shared": model,
        "perturbed": replace(model, decay=model.decay**model_settings["perturbed_decay_exponent"],
                             loading=model.loading * model_settings["perturbed_loading_multiplier"]),
    }
    prep_arms = {"raw_fixed_scale": False, "masked_ewma": True}
    caps = protocol["conditional_caps_l2"]
    ref = {p: _warm(raw, model, stationary, prefix, prefix, masked, offset, dt) for p, masked in prep_arms.items()}
    perturb_readout = model.eye / np.sqrt(len(model.decay))
    policy_fingerprints = {
        key: [{"seed": s, "sha256": sha256(np.ascontiguousarray(plan, dtype="<i8")).hexdigest()} for s, plan in by_seed.items()]
        for key, by_seed in plans.items()
    }
    worlds = {}
    for mid, g in model_variants.items():
        prewarm = {p: _warm(raw, g, stationary, warm, prefix, masked, offset, dt) for p, masked in prep_arms.items()}
        result = {p: {key: {kind: {"replays": 0, "trajectories": 0, "within_conditional_caps": 0, "maxima": {}}
                            for kind in ("nominal", "stress")} for key in plans} for p in prep_arms}
        for key, by_seed in plans.items():
            for seed, plan in by_seed.items():
                for slots, arr in zip(slots_list, arrivals, strict=True):
                    op = _operators(g, model, prewarm["raw_fixed_scale"].covariance, ref["raw_fixed_scale"].covariance,
                                    plan, arr, key == "scheduled_ack_cursor")
                    envelope = _envelope(np.stack([packet.phi for packet in op]), perturb_readout, dt, L)
                    for p, masked in prep_arms.items():
                        row = _replay(g, model, prewarm[p], ref[p], op, envelope, caps, masked, prefix, dt)
                        _record(result[p][key]["stress" if slots else "nominal"], row, slots, seed)
        worlds[mid] = result
    return {
        "schema": "magi_v2.z1_s_fault_audit.results.v1", "protocol_commit": PROTOCOL_COMMIT,
        "protocol_sha256": PROTOCOL_SHA256, "scope": protocol["scope"], "evaluated_drop_slot_profiles": slots_list,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": version("scipy")},
        "synthetic_raw_sha256": sha256(raw).hexdigest(), "fixed_plan_fingerprints": policy_fingerprints, "worlds": worlds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw_protocol = PROTOCOL.read_bytes()
    if sha256(raw_protocol).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Fault protocol differs from the pre-score freeze")
    if args.out.exists():
        parser.error("output exists; an audit never replaces a previous run")
    protocol = json.loads(raw_protocol)
    if protocol["schema"] != "magi_v2.z1_s_fault_audit.protocol.v1":
        raise ValueError("Unsupported fault audit protocol")
    result = run_audit(protocol)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"wrote {args.out}: {len(result['evaluated_drop_slot_profiles'])} profiles, four synthetic worlds, no animal scoring")


if __name__ == "__main__":
    main()
