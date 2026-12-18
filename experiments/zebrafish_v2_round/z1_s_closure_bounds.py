"""Composed per-source, finite-horizon bounds; reuse the original audit unchanged."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations

import numpy as np

from . import z1_s_fault_audit as audit, z1_x_budget_and_sync as zx

CAP_KEYS = ("reference_innovation", "delivered_preprocessing_difference", "previous_reference_state")


@dataclass(frozen=True)
class Norms:
    initial_energy: float
    initial_terminal: float
    split_energy: np.ndarray
    composed_energy: np.ndarray
    split_terminal: np.ndarray
    composed_terminal: np.ndarray

    def bounds(self, initial, inputs) -> tuple[np.ndarray, ...]:
        return (self.initial_energy * initial + np.sum(self.split_energy * inputs, axis=(-2, -1)),
                self.initial_energy * initial + np.sum(self.composed_energy * inputs, axis=(-2, -1)),
                self.initial_terminal * initial + np.sum(self.split_terminal * inputs, axis=(-2, -1)),
                self.initial_terminal * initial + np.sum(self.composed_terminal * inputs, axis=(-2, -1)))


def _root_largest(gram: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, np.linalg.eigvalsh((gram + gram.T) * 0.5)[-1])))


def composed_norms(phis: np.ndarray, readout: np.ndarray, dt: float,
                   forcing: tuple[tuple[np.ndarray, ...], ...]) -> Norms:
    """Each source enters after its step. The initial state has no immediate readout."""
    if len(phis) == 0 or len(phis) != len(forcing):
        raise ValueError("Each recovery step must have its actual propagation and sources")
    task = dt * (readout.T @ readout)
    gram = task
    terminal = np.eye(phis.shape[-1])
    split = np.empty((len(phis), len(forcing[0])))
    tight, final_split, final_tight = (np.empty_like(split) for _ in range(3))
    for i in range(len(phis)-1, -1, -1):
        sg, st = _root_largest(gram), np.linalg.norm(terminal, 2)
        for j, source in enumerate(forcing[i]):
            source_norm = np.linalg.norm(source, 2)
            split[i, j] = sg * source_norm
            tight[i, j] = _root_largest(source.T @ gram @ source)
            final_split[i, j] = st * source_norm
            final_tight[i, j] = np.linalg.norm(terminal @ source, 2)
        terminal = terminal @ phis[i]
        gram = phis[i].T @ gram @ phis[i]
        if i > 0:
            gram += task
    return Norms(_root_largest(gram), float(np.linalg.norm(terminal, 2)), split, tight, final_split, final_tight)


def compare_path_bounds(norms: Norms, initial, inputs, root_j, terminal, tol: float) -> tuple[np.ndarray, ...]:
    old, new, old_final, new_final = norms.bounds(initial, inputs)
    if (np.any(new > old + tol) or np.any(new_final > old_final + tol)
            or np.any(root_j > new + tol) or np.any(terminal > new_final + tol)):
        raise AssertionError("Composed bound increased or failed to enclose a qualified path")
    return old, new, old_final, new_final


def _locked_world(protocol: dict, original: dict):
    model, stationary, raw = audit._synthetic(protocol)
    plans = audit._plans(protocol, model, stationary)
    fingerprints = {policy: [{"seed": seed, "sha256": sha256(np.ascontiguousarray(plan, dtype="<i8")).hexdigest()}
                             for seed, plan in variants.items()] for policy, variants in plans.items()}
    if (sha256(raw).hexdigest() != original["synthetic_raw_sha256"]
            or fingerprints != original["fixed_plan_fingerprints"]):
        raise AssertionError("Pinned synthetic trajectories or compiled policies changed")
    return model, stationary, raw, plans, fingerprints


def _audit_parity(recomputed: dict, original: dict, tol: float) -> float:
    difference = 0.0
    if set(recomputed) != set(original):
        raise AssertionError("Recomputed synthetic world or policy keys differ")
    for key, value in recomputed.items():
        previous = original[key]
        if key in ("replays", "trajectories", "within_conditional_caps"):
            if value != previous:
                raise AssertionError(f"Archived synthetic count differs: {key}")
        elif key == "maxima":
            if set(value) != set(previous):
                raise AssertionError("Archived synthetic summary fields differ")
            for metric, maximum in value.items():
                diff = abs(maximum["value"] - previous[metric]["value"])
                if diff > tol:
                    raise AssertionError(f"Synthetic archive parity failed for {metric}: {diff}")
                difference = max(difference, diff)
        else:
            difference = max(difference, _audit_parity(value, previous, tol))
    return difference


def run(protocol: dict, original: dict, checks: dict) -> dict:
    model, stationary, raw, plans, fingerprints = _locked_world(protocol, original)
    fault = protocol["fault_set"]
    profiles = ((), *combinations(range(fault["prefix_slots"]), fault["drop_slots_per_stress_profile"]))
    if ([list(x) for x in profiles] != original["evaluated_drop_slot_profiles"]
            or len(profiles) != checks["expected_fault_profiles"]):
        raise AssertionError("Fault profiles differ from the locked v1 audit")
    warm, frames = protocol["warm_frames"], protocol["restore_frames"]
    prefix = warm + max(protocol["design_gaps_frames"])
    offset = protocol["synthetic_world"]["raw_offset"]
    dt, block = protocol["dt_s"], protocol["block_frames"]
    settings = protocol["arms"]
    perturbed = replace(model, decay=model.decay**settings["perturbed_decay_exponent"],
                        loading=model.loading*settings["perturbed_loading_multiplier"])
    preprocessing = {"raw_fixed_scale": False, "masked_ewma": True}
    reference = {arm: audit._warm(raw, model, stationary, prefix, prefix, masked, offset, dt)
                 for arm, masked in preprocessing.items()}
    readout = model.eye / np.sqrt(len(model.decay))
    caps = protocol["conditional_caps_l2"]
    primitive = np.array([caps[key] for key in CAP_KEYS])
    limits = {"masked_ewma": primitive, "raw_fixed_scale": primitive * [1., 0., 1.]}
    arrival_masks = [zx.build_arrivals(frames, fault["frames_per_slot"], slots) for slots in profiles]
    tol = checks["operator_abs_tol"]
    all_case_rows, worlds, parity_worlds = [], {}, {}

    def tower():
        return {arm: {p: {k: {"replays": 0, "trajectories": 0, "within_conditional_caps": 0, "maxima": {}}
                          for k in ("nominal", "stress")} for p in plans} for arm in preprocessing}

    max_initial_error = 0.0
    max_operator_increase = 0.0
    max_step_residual = 0.0
    for branch, receive_model in (("shared", model), ("perturbed", perturbed)):
        prior = {arm: audit._warm(raw, receive_model, stationary, warm, prefix, masked, offset, dt)
                 for arm, masked in preprocessing.items()}
        legacy, summary = tower(), tower()
        for policy, variants in plans.items():
            for seed, plan in variants.items():
                for slots, arrivals in zip(profiles, arrival_masks, strict=True):
                    kind = "stress" if slots else "nominal"
                    op = audit._operators(receive_model, model, prior["raw_fixed_scale"].covariance,
                                          reference["raw_fixed_scale"].covariance, plan, arrivals,
                                          policy == "scheduled_ack_cursor")
                    phis = np.stack([packet.phi for packet in op])
                    source_maps = tuple((p.delta_gain, p.K_g, p.model_forcing) for p in op)
                    existing = audit._envelope(phis, readout, dt, block)
                    norms = composed_norms(phis, readout, dt, source_maps)
                    max_operator_increase = max(max_operator_increase,
                                                float((norms.composed_energy-norms.split_energy).max()),
                                                float((norms.composed_terminal-norms.split_terminal).max()))
                    max_initial_error = max(max_initial_error, abs(norms.initial_energy-existing.energy[0]),
                                            abs(norms.initial_terminal-existing.terminal[0]))
                    for prep, masked in preprocessing.items():
                        row = audit._replay(receive_model, model, prior[prep], reference[prep], op,
                                            existing, caps, masked, prefix, dt)
                        audit._record(legacy[prep][policy][kind], row, slots, seed)
                        # Under the original caps all paths in a scenario must qualify. A common
                        # bound exceeding the scenario peak therefore verifies every trajectory.
                        if row["within_conditional_caps"] != row["trajectories"]:
                            raise AssertionError("A trajectory escaped the historical primitive caps")
                        inputs = limits[prep]
                        o, n, ot, nt = compare_path_bounds(norms, caps["initial_difference"], inputs,
                                                           row["peak_root_empirical_J"], row["peak_terminal_error_l2"], tol)
                        if (abs(o-row["conditional_root_J_bound"]) > tol
                                or abs(ot-row["conditional_terminal_bound_l2"]) > tol):
                            raise AssertionError("Split-norm baseline changed")
                        max_step_residual = max(max_step_residual, row["recursion_residual_max"])
                        out = {"trajectories": row["trajectories"], "within_conditional_caps": row["within_conditional_caps"],
                               "old_root_J_bound": float(o), "composed_root_J_bound": float(n),
                               "old_terminal_bound": float(ot), "composed_terminal_bound": float(nt),
                               "actual_peak_root_J": float(row["peak_root_empirical_J"]),
                               "actual_peak_terminal": float(row["peak_terminal_error_l2"]) }
                        audit._record(summary[prep][policy][kind], out, slots, seed)
                        all_case_rows.append({"model": branch, "preprocessing": prep, "policy": policy, "seed": seed,
                                              "drop_slots": list(slots), "coverage_pass": True, **out,
                                              "root_J_initial_contribution": norms.initial_energy*caps["initial_difference"],
                                              "root_J_split_by_source": (norms.split_energy*inputs).sum(axis=0).tolist(),
                                              "root_J_composed_by_source": (norms.composed_energy*inputs).sum(axis=0).tolist()})
        worlds[branch], parity_worlds[branch] = summary, legacy
    parity = _audit_parity(parity_worlds, original["worlds"], checks["parity_abs_tol"])
    count = sum(row["within_conditional_caps"] for row in all_case_rows)
    if (len(all_case_rows) != checks["expected_replays"] or count != checks["expected_in_cap_trajectories"]
            or max_initial_error > tol or max_operator_increase > tol):
        raise AssertionError("Synthetic coverage or operator agreement violated the lock")
    return {"acceptance": {"pass": True, "fault_profiles": len(profiles), "replays": len(all_case_rows),
                           "in_cap_and_covered_trajectories": count, "old_archive_parity_max_abs": parity,
                           "initial_operator_parity_max_abs": max_initial_error,
                           "max_composed_operator_increase": max_operator_increase,
                           "step_recursion_max_abs": max_step_residual},
            "primitive_caps_l2": caps, "source_columns": list(CAP_KEYS), "fixed_plan_fingerprints": fingerprints,
            "worlds": worlds, "cases": all_case_rows}
