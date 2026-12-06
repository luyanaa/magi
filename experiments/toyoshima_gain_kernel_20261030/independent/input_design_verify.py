"""Independent reproduction of the FROZEN command-only design diagnostic.

Source of truth: `protocol.json` -> `finite_design_input_only_diagnostic_card`.
Rewritten from the card's declared arrays; no RNG use, no seed retuning, no
schedule optimisation, no neural Y, no fits.

This is a TECHNICAL reproduction of a diagnostic that was already observed
BEFORE the protocol was frozen. It is NOT new neural validation, NOT evidence of
causal identifiability, NOT a PE-condition check, and says nothing about
calcium-history rank.

Waveform reconstruction (card `common_grid.initial_state` + `filter_definition`):
  * u = 0 strictly before the first changed frame;
  * the first changed frame uses u at that frame, and the causal recurrence is
    applied THERE: v = (1 - exp(-dt/tau)) * u0  (i.e. a state of 0 immediately
    before, not a delayed zero output);
  * intervals are half-open [start, start+dwell) on the 0.25 s grid.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CARD_KEYS = ("fixed30_binary", "fixed30_three_level", "aperiodic_binary", "aperiodic_three_level")
TAUS = (1.0, 3.0, 10.0, 30.0)


def load_card(protocol_path: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    return protocol["finite_design_input_only_diagnostic_card"]


def waveform(dwell_seconds: list[float], concentration_mM: list[float], card: dict) -> dict:
    """Rebuild u, the nominal frame clock, and the first-changed-frame index."""
    grid = card["common_grid"]
    dt = float(grid["dt_seconds"])
    n = int(grid["samples"])
    total = float(grid["duration_seconds"])

    if len(dwell_seconds) != len(concentration_mM):
        raise ValueError("dwell/concentration length mismatch")
    if abs(sum(dwell_seconds) - total) > 1e-9:
        raise ValueError(f"dwell sum {sum(dwell_seconds)} != declared duration {total}")

    u = np.zeros(n, dtype=np.float64)
    edges_frames = []
    t = 0.0
    for dwell, level in zip(dwell_seconds, concentration_mM):
        lo = int(round(t / dt))
        hi = int(round((t + dwell) / dt))
        u[lo:hi] = (float(level) - 50.0) / 25.0
        edges_frames.append((lo, hi, float(level)))
        t += dwell
    if int(round(t / dt)) != n:
        raise ValueError("intervals do not tile the declared grid")

    # first changed frame = first index whose u differs from the initial 0.0
    changed = np.flatnonzero(u != 0.0)
    first = int(changed[0])
    # card: 'u=0 before the first change' -> everything before is zero
    if u[:first].any():
        raise ValueError("u is not zero before the first changed frame")
    return {"u": u, "first_changed_frame": first, "edges": edges_frames, "dt": dt}


def causal_filter(u: np.ndarray, tau: float, dt: float, first: int) -> np.ndarray:
    """f[t] = a*f[t-1] + (1-a)*u[t], a = exp(-dt/tau).

    The pre-stimulus state is an EXPLICIT zero-initialized accumulator, not a
    stored sample: ``v = np.zeros_like(u)`` is the state, and the recurrence is
    first applied AT the first changed frame, so ``v[first] = (1-a)*u[first]``
    (not a delayed zero).

    Do NOT check the pre-state by indexing ``v[first - 1]``: when ``first == 0``
    that expression is ``v[-1]``, which NumPy wraps to the LAST sample, so it is
    the end-of-record value rather than anything preceding stimulation. In this
    grid ``first`` is 0 for all four declared schedules, so that index is never
    pre-state evidence. The pre-state is established by the zero initialization
    above plus the first-frame formula, and by the assertion that ``u`` is zero
    on every frame before ``first``.
    """
    a = float(np.exp(-dt / tau))
    v = np.zeros_like(u)  # explicit zero accumulator = the pre-stimulus state
    v[first] = (1.0 - a) * u[first]
    for t in range(first + 1, u.size):
        v[t] = a * v[t - 1] + (1.0 - a) * u[t]
    return v


def report(name: str, X: np.ndarray, dt: float, first: int) -> dict:
    sv = np.linalg.svd(X, compute_uv=False)
    smax = float(sv.max())
    tol = max(X.shape) * np.finfo(np.float64).eps * smax
    rank = int(np.sum(sv > tol))

    raw_cond = float(smax / sv.min()) if sv.min() > 0 else None
    zero_sv = bool(sv.min() <= tol)

    centered = X - X.mean(axis=0, keepdims=True)
    sd = centered.std(axis=0, ddof=0)
    safe = np.where(sd > 0, sd, 1.0)
    Z = centered / safe
    sv_z = np.linalg.svd(Z, compute_uv=False)
    smax_z = float(sv_z.max())
    tol_z = max(Z.shape) * np.finfo(np.float64).eps * smax_z
    rank_z = int(np.sum(sv_z > tol_z))
    cond_z = float(smax_z / sv_z.min()) if sv_z.min() > 0 else None

    return {
        "case": name,
        "shape": list(X.shape),
        "raw_singular_values": [float(v) for v in sv],
        "raw_smax": smax,
        "rank_tolerance": float(tol),
        "rank": rank,
        "rank_deficient": rank < X.shape[1],
        "raw_condition_2norm": raw_cond,
        "raw_condition_is_undefined": bool(zero_sv),
        "centered_population_sd": [float(v) for v in sd],
        "zero_variance_columns": [int(i) for i, v in enumerate(sd) if v == 0],
        "centered_norm_singular_values": [float(v) for v in sv_z],
        "centered_rank": rank_z,
        "centered_condition_2norm": cond_z,
        "centered_condition_is_undefined": bool(sv_z.min() <= tol_z),
        "first_changed_frame": int(first),
    }


def build(card: dict) -> dict:
    grid = card["common_grid"]
    dt = float(grid["dt_seconds"])
    out = {"cases": {}}
    for key in CARD_KEYS:
        sched = card[key]
        w = waveform(sched["dwell_seconds"], sched["concentration_mM"], card)
        u, first = w["u"], w["first_changed_frame"]
        filters = np.column_stack([causal_filter(u, tau, dt, first) for tau in TAUS])
        X5 = np.column_stack([u, filters])
        X6 = np.column_stack([u, u * u, filters])

        u2_plus_u = u * u + u
        alias = {
            "max_abs_u2_plus_u": float(np.abs(u2_plus_u).max()),
            "u2_equals_minus_u_exactly": bool(np.abs(u2_plus_u).max() == 0.0),
            "distinct_levels": sorted({float(v) for v in np.unique(u)}),
        }

        entry = {
            "schedule": {k: sched[k] for k in ("dwell_seconds", "concentration_mM")},
            "u_summary": {
                "min": float(u.min()),
                "max": float(u.max()),
                "nonzero_count": int(np.count_nonzero(u)),
                "first_changed_frame": first,
                "interval_edges_frames": [[int(a), int(b), float(c)] for a, b, c in w["edges"]],
            },
            "alias": alias,
            "X5_u_f1_f3_f10_f30": report(f"{key}:X5", X5, dt, first),
            "X6_u_u2_f1_f3_f10_f30": report(f"{key}:X6", X6, dt, first),
        }
        out["cases"][key] = entry
    return out


def compare_to_planning(result: dict, planning: dict) -> dict:
    """Compare against the PRE-FREEZE observed planning values, only after computing.

    Comparison is on singular values, rank and 2-norm condition. A rank-deficient
    matrix has Smin at floating-point noise level, so its condition number is
    reported as a ratio for continuity but marked as an unstable artifact: the
    ratio's digits are NOT asserted.
    """
    out = {}
    for case, entry in result["cases"].items():
        mine5 = entry["X5_u_f1_f3_f10_f30"]
        mine6 = entry["X6_u_u2_f1_f3_f10_f30"]
        plan5 = planning[case]["linear_filterbank_u_filters"]
        plan6 = planning[case]["input_basis_u_u2_filters"]

        d_sv5 = float(np.max(np.abs(np.array(mine5["raw_singular_values"]) - np.array(plan5["raw_singular_values"]))))
        dz5 = float(np.max(np.abs(
            np.array(mine5["centered_norm_singular_values"]) - np.array(plan5["centered_unit_rms_singular_values"])
        )))
        d_sv6 = float(np.max(np.abs(np.array(mine6["raw_singular_values"])[:5] - np.array(plan6["raw_singular_values"])[:5])))
        dz6 = float(np.max(np.abs(
            np.array(mine6["centered_norm_singular_values"])[:5]
            - np.array(plan6["centered_unit_rms_singular_values"])[:5]
        )))

        out[case] = {
            "x5_max_abs_singular_value_diff": d_sv5,
            "x5_max_abs_centered_diff": dz5,
            "x6_max_abs_singular_value_diff_first5": d_sv6,
            "x6_max_abs_centered_diff_first5": dz6,
            "x5_rank_matches": bool(mine5["rank"] == plan5["rank"] == 5),
            "x6_rank_matches": bool(mine6["rank"] == plan6["rank"]),
            "x5_raw_condition_matches": bool(abs(mine5["raw_condition_2norm"] - plan5["condition_2_raw"]) < 1e-6),
            "x5_centered_condition_matches": bool(abs(mine5["centered_condition_2norm"] - plan5["condition_2_centered_unit_rms"]) < 1e-6),
            "full_rank_condition_agrees_within_roundoff": bool(
                mine5["rank"] == 5 and abs(mine5["raw_condition_2norm"] - plan5["condition_2_raw"]) < 1e-6
            ),
            "rank_deficient_condition_is_unstable_artifact": bool(mine6["rank_deficient"]),
            "reproduced": bool(
                mine5["rank"] == plan5["rank"] == 5
                and mine6["rank"] == plan6["rank"]
                and abs(mine5["raw_condition_2norm"] - plan5["condition_2_raw"]) < 1e-6
                and abs(mine5["centered_condition_2norm"] - plan5["condition_2_centered_unit_rms"]) < 1e-6
            ),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="independent command-only design reproduction")
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--npz", type=Path, default=None)
    parser.add_argument(
        "--planning",
        type=Path,
        default=None,
        help="metadata_feasibility.json holding the pre-freeze observed planning values",
    )
    args = parser.parse_args()

    result = build(load_card(args.protocol))
    result["scope_and_labels"] = {
        "what_this_is": "TECHNICAL reproduction of a command-only design diagnostic that was "
        "already OBSERVED BEFORE the protocol was frozen (card status says so).",
        "what_this_is_not": [
            "new neural validation",
            "evidence of causal identifiability",
            "a persistent-excitation (PE) condition check",
            "any statement about calcium-history rank, controllability, or cross-protocol validity",
        ],
        "inputs": "only the declared dwell/concentration arrays, dt, duration and samples from "
        "protocol.json finite_design_input_only_diagnostic_card; no RNG, no seed retuning, "
        "no schedule optimisation, no neural Y, no fits",
        "filter_event_order": "state is 0 immediately BEFORE the first changed frame and that frame "
        "applies the recurrence, so f[first]=(1-exp(-dt/tau))*u[first] and is NOT a delayed zero",
        "condition_numbers": "for rank-deficient X6 the smallest singular value is floating-point "
        "noise; the ratio is preserved for continuity but its trailing digits are NOT asserted, "
        "and an exact-degenerate condition is labelled undefined rather than reported as a "
        "precision-bearing finite value",
        "binary_vs_three_level": "binary u in {0,-1} gives u^2=-u EXACTLY, so the quadratic term "
        "adds no direction; the 37.5 mM level breaks ONLY that one quadratic alias",
        "periodic_note": "the LINEAR five-column filterbank is already full rank on the fixed "
        "periodic schedule, so there is no blanket claim that periodic input is non-identifiable",
    }
    # Derived, computed observations (not new claims): report the binary-vs-jitter
    # comparison and the already-full-rank linear bank, straight from the cases.
    c = result["cases"]
    k_fixed = c["fixed30_binary"]["X5_u_f1_f3_f10_f30"]["raw_condition_2norm"]
    k_aper = c["aperiodic_binary"]["X5_u_f1_f3_f10_f30"]["raw_condition_2norm"]
    result["derived_observations"] = {
        "linear_five_rank_on_all_four_schedules": {
            k: c[k]["X5_u_f1_f3_f10_f30"]["rank"] for k in c
        },
        "linear_five_is_full_rank_everywhere": all(
            c[k]["X5_u_f1_f3_f10_f30"]["rank"] == 5 for k in c
        ),
        "binary_jitter_condition_change": {
            "fixed30_binary_kappa2": k_fixed,
            "aperiodic_binary_kappa2": k_aper,
            "relative_change": float(abs(k_aper - k_fixed) / k_fixed),
            "note": "aperiodic dwell only slightly changes the 2-norm condition of the linear "
            "five-column bank; it does not turn a full-rank bank into a deficient one",
        },
        "six_column_binary_rank": {
            k: c[k]["X6_u_u2_f1_f3_f10_f30"]["rank"] for k in c
        },
        "three_level_breaks_only_the_quadratic_alias": {
            k: c[k]["alias"]["u2_equals_minus_u_exactly"] for k in c
        },
    }
    if args.planning is not None:
        planning = json.loads(args.planning.read_text())["input_design_diagnostic"]["results"]
        result["planning_comparison"] = compare_to_planning(result, planning)
        result["planning_comparison_scope"] = (
            "Compared ONLY after independent computation. Rank-deficient X6 condition numbers are "
            "preserved as ratios but their trailing digits are NOT asserted (Smin is float noise)."
        )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.npz is not None:
        arrays = {}
        card = load_card(args.protocol)
        dt = float(card["common_grid"]["dt_seconds"])
        for key in CARD_KEYS:
            sched = card[key]
            w = waveform(sched["dwell_seconds"], sched["concentration_mM"], card)
            u, first = w["u"], w["first_changed_frame"]
            filters = np.column_stack([causal_filter(u, tau, dt, first) for tau in TAUS])
            arrays[f"{key}__u"] = u
            arrays[f"{key}__f1"] = filters[:, 0]
            arrays[f"{key}__f3"] = filters[:, 1]
            arrays[f"{key}__f10"] = filters[:, 2]
            arrays[f"{key}__f30"] = filters[:, 3]
            arrays[f"{key}__X5"] = np.column_stack([u, filters])
            arrays[f"{key}__X6"] = np.column_stack([u, u * u, filters])
        np.savez_compressed(args.npz, **arrays)
    return 0


if __name__ == "__main__":
    sys.exit(main())
