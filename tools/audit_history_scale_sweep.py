#!/usr/bin/env python3
"""A3b history-scale sweep: time resolution x coverage x source mechanism.

For every TDE width (refit on the recording's training prefix, plus the
frozen all-cohort basis at 300) and every history scheme this runs the A3b
joint multi-horizon oracle (futures 2/5/10 s) on two sources:

* ``var1``  -- the Yule-Walker VAR(1) fitted to the recording's raw calcium
  (dynamics correlation + projection);
* ``white`` -- ``F = 0`` with the *same* stationary single-frame covariance
  and the same projector (pure delay-window / overlap mechanism).

History schemes: equal-spacing (fine/medium/coarse), non-uniform controls
with the same three sample points and the same farthest coverage
(8,16,123 / 8,41,123 / 41,82,123) and a nested chain
(41,82,123) subset (8,41,82,123) subset (8,16,24,41,82,123) whose exact
Gaussian oracle must satisfy ``I(Y+;H0|Z) <= I(Y+;H1|Z) <= I(Y+;H2|Z)``
and non-increasing weighted optimal risk.  Window-overlap ratios
``O(m, h) = max(0, m-h)/m`` are recorded for every history offset and for
the target windows (``O(m, h+tau)``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    AnalyticProjection,
    _fit_single_recording_basis,
    _fit_var1,
    _load_recording_local,
)
from toyoshima_transfer import (  # noqa: E402
    nearest_native_lag,
    shared_basis_projection,
    split_raw_time,
)


def _parse_args() -> argparse.Namespace:
    profile_default = ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--profile", type=Path, default=profile_default)
    parser.add_argument("--widths", type=int, nargs="+", default=[30, 60, 120, 300])
    parser.add_argument("--future-s", type=float, nargs="+", default=[2.0, 5.0, 10.0])
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _overlap(width: int, offset: int) -> float:
    """Fraction of the raw window still shared by an occurrence h frames back."""
    return float(max(0, width - offset)) / float(width)


def _compact(analysis: dict[str, Any], *, eps: float = 0.05) -> dict[str, Any]:
    key = f"mse_epsilon_{eps:g}"
    curve = analysis["rank_curve"]
    r_star = analysis["min_rank_for_residual"][key]
    r_eff = min(int(r_star), analysis["max_useful_rank"])
    entry = curve[str(4)] if "4" in curve else None
    stability = analysis["perturbation_stability"] or {}
    return {
        "information_joint_nats": analysis["joint_information_nats"],
        "information_from_spectrum_nats": analysis[
            "joint_information_from_spectrum_nats"],
        "total_mse_gain_weighted": analysis["total_mse_gain_weighted"],
        "r_star_weighted_5pct": r_star,
        "all_horizons_5pct": analysis["all_horizons_min_rank"][
            f"all_horizons_epsilon_{eps:g}"],
        "max_single_horizon_r_star": analysis["max_single_horizon_r_star"],
        "mse_spectral_gap_top1_over_top2": analysis[
            "mse_spectral_gap_top1_over_top2"],
        "canonical_rho_gap_top1_minus_top2": analysis[
            "canonical_rho_gap_top1_minus_top2"],
        "per_horizon_marginal_information_nats": analysis[
            "contract_checks"]["information_marginals_nats"],
        "contract_chain_rule_holds": analysis["contract_checks"][
            "information_chain_rule_holds"],
        "contract_mse_identity_holds": analysis["contract_checks"][
            "delta_mse_identity_holds"],
        "joint_covariance_relative_min_eigenvalue": analysis[
            "joint_covariance"]["relative_min_eigenvalue"],
        "jitter_escalations": analysis["joint_covariance"][
            "jitter_escalations"],
        "perturbation_information_relative_change": stability.get(
            "joint_information_relative_change"),
        "perturbation_mse_relative_change": stability.get(
            "total_mse_relative_change"),
        "perturbation_r_star": (
            stability.get("perturbed_r_star", {}).get(key)
            if stability else None),
        "rank_4_fraction": (
            entry["mse_gain_fraction"] if entry else None),
        "per_horizon_gain_fraction_at_r_star": (
            analysis.get("joint_subspace_at_rank") or {}
        ).get("per_horizon_gain_fraction"),
    }


def main() -> None:
    args = _parse_args()
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in
            __import__("csv").DictReader(
                (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    if args.sample_id not in rows:
        raise SystemExit(f"{args.sample_id} is absent from the manifest")
    recording = _load_recording_local(data_root, rows[args.sample_id])
    dt_s = float(recording["dt_s"])
    split = split_raw_time(
        recording["calcium"], recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)

    future_frames = [nearest_native_lag(dt_s, tau)[0] for tau in args.future_s]
    tau_min, tau_max = min(future_frames), max(future_frames)
    schemes = {
        "fine": [tau_min, 2 * tau_min, 3 * tau_min],
        "medium": [
            nearest_native_lag(dt_s, 5.0)[0] * 1,
            nearest_native_lag(dt_s, 5.0)[0] * 2,
            nearest_native_lag(dt_s, 5.0)[0] * 3],
        "coarse": [tau_max, 2 * tau_max, 3 * tau_max],
        "nonuniform_A": [tau_min, 2 * tau_min, 3 * tau_max],
        "nonuniform_B": [tau_min, tau_max, 3 * tau_max],
        "nonuniform_C": [tau_max, 2 * tau_max, 3 * tau_max],
        "nested_0": [tau_max, 2 * tau_max, 3 * tau_max],
        "nested_1": sorted([tau_min, tau_max, 2 * tau_max, 3 * tau_max]),
        "nested_2": sorted([tau_min, 2 * tau_min, 3 * tau_min,
                            tau_max, 2 * tau_max, 3 * tau_max]),
    }
    operator, covariance = _fit_var1(recording["calcium"])
    from scipy.linalg import solve_discrete_lyapunov
    stationary = solve_discrete_lyapunov(operator, covariance)
    stationary = (stationary + stationary.T) * 0.5

    output: dict[str, Any] = {
        "schema": "toyoshima_history_scale_sweep_v1",
        "sample": {"sample_id": args.sample_id, "dt_s": dt_s,
                   "frames": int(recording["calcium"].shape[1])},
        "time_index_map": {
            "future_requested_s": [float(t) for t in args.future_s],
            "future_frames": [int(f) for f in future_frames],
            "future_actual_s": [float(f * dt_s) for f in future_frames],
            "schemes_frames": {k: [int(v) for v in values]
                               for k, values in schemes.items()},
            "schemes_actual_s": {
                k: [float(v * dt_s) for v in values]
                for k, values in schemes.items()},
            "rounding": "frames = floor(requested_s / dt_s + 0.5)",
        },
        "overlap_by_width": {},
        "grid": {},
        "nested_contracts": {},
        "notes": [
            "white = F=0 with the matched stationary covariance and the same "
            "projector: pure delay-window overlap mechanism",
            "var1 = Yule-Walker VAR(1) of the raw calcium: dynamics + overlap",
            "nested_0 subset nested_1 subset nested_2: the exact Gaussian "
            "oracle must be monotone in information and weighted optimal risk",
            "m >= 300 cells are perturbation-sensitive; quote r* with the "
            "stability fields",
        ],
    }
    basis_variants: list[tuple[str, np.ndarray, list[str]]] = []
    for width in args.widths:
        coefficients, basis_names, _ = _fit_single_recording_basis(
            split.train_calcium, recording["names"], int(width),
            int(profile["components"]), args.seed, args.rica_max_iter)
        basis_variants.append((f"{int(width)}:refit", coefficients, basis_names))
        if int(width) == int(profile["embed_width"]):
            mat = scipy.io.loadmat(
                (ROOT / profile["basis_mat"]).resolve(),
                variable_names=["coeffEmbed2", "strNamesOrdered"])
            frozen = np.asarray(mat["coeffEmbed2"], dtype=np.float64)
            frozen_names = [str(x[0]) for x in mat["strNamesOrdered"].ravel()]
            basis_variants.append((f"{int(width)}:frozen", frozen, frozen_names))

    for variant_key, coefficients, basis_names in basis_variants:
        width = int(variant_key.split(":")[0])
        shared_names, projector, rank, condition, _ = shared_basis_projection(
            coefficients, basis_names, (recording["names"],))
        if rank < coefficients.shape[0]:
            output["grid"][variant_key] = {"status": "rank_deficient"}
            continue
        channel_index = [recording["names"].index(name) for name in shared_names]
        sub_operator = operator[np.ix_(channel_index, channel_index)]
        sub_covariance = covariance[np.ix_(channel_index, channel_index)]
        sub_stationary = stationary[np.ix_(channel_index, channel_index)]
        sources = {
            "var1": (sub_operator, sub_covariance),
            "white": (np.zeros_like(sub_operator), sub_stationary),
        }
        overlaps = {}
        for name, values in schemes.items():
            offsets = sorted(set(values + [
                int(value + tau) for value in values
                for tau in future_frames]))
            overlaps[name] = {
                "history_frames": [int(v) for v in values],
                "history_overlap": [_overlap(int(width), int(v))
                                    for v in values],
                "target_overlap": [
                    [_overlap(int(width), int(v + tau))
                     for tau in future_frames] for v in values],
            }
        output["overlap_by_width"][variant_key] = overlaps

        width_entry: dict[str, Any] = {}
        for source_name, (source_operator, source_covariance) in sources.items():
            analytic = AnalyticProjection(
                source_operator, source_covariance, projector, int(width))
            source_entry: dict[str, Any] = {}
            subspaces: dict[str, tuple[int, np.ndarray]] = {}
            geometry_material: dict[str, dict[str, Any]] = {}
            for scheme_name, history_frames in schemes.items():
                analysis = analytic.joint_history_analysis(
                    future_frames, [int(v) for v in history_frames],
                    subspace_rank=-1)
                source_entry[scheme_name] = _compact(analysis)
                block = analysis["joint_subspace_at_rank"]
                if block is not None:
                    subspaces[scheme_name] = (
                        int(block["rank"]),
                        np.asarray(block["basis_u_space"], dtype=np.float64))
                    geometry_material[scheme_name] = {
                        "rank": int(block["rank"]),
                        "V": np.asarray(block["basis_coefficient_space"],
                                        dtype=np.float64),
                        "C": np.asarray(block["future_cross_covariance"],
                                        dtype=np.float64),
                        "T_future": np.asarray(
                            block["future_conditional_covariance"],
                            dtype=np.float64),
                    }
            rotation: dict[str, Any] = {}
            for scheme_a, scheme_b in (
                    ("fine", "medium"), ("fine", "coarse"),
                    ("medium", "coarse"), ("nonuniform_A", "nonuniform_C"),
                    ("nonuniform_B", "nonuniform_C")):
                rank_a, basis_a = subspaces[scheme_a]
                rank_b, basis_b = subspaces[scheme_b]
                if rank_a < 1 or rank_b < 1:
                    continue
                if basis_a.shape[0] != basis_b.shape[0]:
                    # different history counts -> different u-space; the
                    # nested chain is covered by the monotonicity contract
                    continue
                singular = np.linalg.svd(basis_a.T @ basis_b,
                                         compute_uv=False)
                angles = np.degrees(np.arccos(np.clip(singular, -1.0, 1.0)))
                rotation[f"{scheme_a}_vs_{scheme_b}"] = {
                    "ranks": [rank_a, rank_b],
                    "angles_deg": angles.tolist(),
                    "mean_angle_deg": float(angles.mean()),
                    "max_angle_deg": float(angles.max()),
                    "mean_cos2_overlap": float(np.mean(singular ** 2)),
                    "whitening": "S^{1/2} u-space, shared per width",
                }
            # ---- cross-history-scale geometry in one Hilbert space -----
            # G_AB = V_A^T Cov(H_A, H_B | Z_t) V_B with V S-orthonormal, so
            # svd(G_AB) is exactly the canonical correlations between the two
            # summary sets; the future-space rotation uses the common target
            # space with metric Cov(Y+|Z_t).  Both are invariant under
            # invertible reparameterizations of either history vector.
            components = analytic.components
            geometry: dict[str, Any] = {}
            for scheme_a, scheme_b in (
                    ("fine", "medium"), ("fine", "coarse"),
                    ("medium", "coarse"), ("nonuniform_A", "nonuniform_C"),
                    ("nonuniform_B", "nonuniform_C")):
                material_a = geometry_material.get(scheme_a)
                material_b = geometry_material.get(scheme_b)
                if (material_a is None or material_b is None
                        or material_a["rank"] < 1 or material_b["rank"] < 1):
                    geometry[f"{scheme_a}_vs_{scheme_b}"] = {
                        "status": "no_history_signal",
                        "ranks": [material_a["rank"] if material_a else None,
                                  material_b["rank"] if material_b else None],
                    }
                    continue
                union = sorted(set(schemes[scheme_a]) | set(schemes[scheme_b]))
                union_analysis = analytic.joint_history_analysis(
                    future_frames, union, perturbation_scale=0.0,
                    expose_history_covariance=True)
                covariance_union = np.asarray(
                    union_analysis["history_covariance_regularized"],
                    dtype=np.float64)
                rows_a = [i for lag in schemes[scheme_a]
                          for i in range(union.index(lag) * components,
                                         (union.index(lag) + 1) * components)]
                rows_b = [i for lag in schemes[scheme_b]
                          for i in range(union.index(lag) * components,
                                         (union.index(lag) + 1) * components)]
                cross = covariance_union[np.ix_(rows_a, rows_b)]
                g_matrix = material_a["V"].T @ cross @ material_b["V"]
                singular = np.linalg.svd(g_matrix, compute_uv=False)
                canonical = np.clip(singular, 0.0, 1.0)
                angles = np.degrees(np.arccos(canonical))
                # future-space rotation (common target space, common metric)
                metric = material_a["T_future"]
                w_a = material_a["C"] @ material_a["V"]
                w_b = material_b["C"] @ material_b["V"]
                def _orthonormalize(w: np.ndarray) -> np.ndarray:
                    gram = w.T @ metric @ w
                    gram = (gram + gram.T) * 0.5
                    values, vectors = np.linalg.eigh(gram)
                    inverse_root = (vectors / np.sqrt(
                        np.maximum(values, 1e-300))) @ vectors.T
                    return w @ inverse_root
                q_a, q_b = _orthonormalize(w_a), _orthonormalize(w_b)
                future_singular = np.linalg.svd(
                    q_a.T @ metric @ q_b, compute_uv=False)
                future_angles = np.degrees(np.arccos(
                    np.clip(future_singular, -1.0, 1.0)))
                geometry[f"{scheme_a}_vs_{scheme_b}"] = {
                    "ranks": [material_a["rank"], material_b["rank"]],
                    "matched_dimensions": int(min(material_a["rank"],
                                                  material_b["rank"])),
                    "unmatched_dimensions": int(abs(material_a["rank"]
                                                    - material_b["rank"])),
                    "history_canonical_correlations": canonical.tolist(),
                    "history_canonical_min": float(canonical.min()),
                    "history_canonical_angles_deg": angles.tolist(),
                    "history_canonical_mean_angle_deg": float(angles.mean()),
                    "history_canonical_max_angle_deg": float(angles.max()),
                    "future_space_angles_deg": future_angles.tolist(),
                    "future_space_mean_angle_deg": float(future_angles.mean()),
                    "future_space_max_angle_deg": float(future_angles.max()),
                    "future_space_mean_cos2_overlap": float(
                        np.mean(future_singular ** 2)),
                    "definition": "G_AB = V_A^T Cov(H_A,H_B|Z) V_B; angles = "
                                  "arccos(svd(G_AB)); invariant under "
                                  "invertible reparameterization",
                }
            width_entry[source_name] = source_entry
            width_entry[f"{source_name}_subspace_rotation"] = rotation
            width_entry[f"{source_name}_hilbert_geometry"] = geometry
            # nested monotonicity contract
            nested_information = [
                source_entry[f"nested_{i}"]["information_joint_nats"]
                for i in range(3)]
            nested_mse = [
                source_entry[f"nested_{i}"]["total_mse_gain_weighted"]
                for i in range(3)]
            nested_entry = {
                "information_nats": nested_information,
                "weighted_mse": nested_mse,
                "information_monotone": bool(
                    nested_information[0] <= nested_information[1] + 1e-9
                    and nested_information[1] <= nested_information[2] + 1e-9),
                "weighted_mse_monotone": bool(
                    nested_mse[0] <= nested_mse[1] + 1e-9
                    and nested_mse[1] <= nested_mse[2] + 1e-9),
            }
            width_entry[source_name] = source_entry
            output["nested_contracts"][f"{variant_key}:{source_name}"] = nested_entry
        output["grid"][variant_key] = width_entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, default=str)

    # console summary: 2D grid of I_joint and r*(5%)
    print(f"\nfutures: {args.future_s} s -> frames {future_frames} "
          f"(actual {[round(f * dt_s, 3) for f in future_frames]} s)")
    for width_key, width_entry in output["grid"].items():
        if "status" in width_entry:
            continue
        print(f"\n== width {width_key}")
        print(f"  {'scheme':14s} {'hist frames':>16s} {'O(m,h)':>22s} | "
              f"{'I_joint var1':>12s} {'r* var1':>7s} | {'I_joint white':>13s} {'r* white':>8s}")
        for scheme_name in schemes:
            var1 = width_entry["var1"][scheme_name]
            white = width_entry["white"][scheme_name]
            hist = output["overlap_by_width"][width_key][scheme_name]
            overlap_text = "/".join(f"{v:.2f}" for v in hist["history_overlap"])
            print(f"  {scheme_name:14s} {str(hist['history_frames']):>16s} "
                  f"{overlap_text:>22s} | {var1['information_joint_nats']:12.4f} "
                  f"{var1['r_star_weighted_5pct']:7d} | "
                  f"{white['information_joint_nats']:13.4f} "
                  f"{white['r_star_weighted_5pct']:8d}")
    print("\nnested-history monotonicity (var1 / white):")
    for key, entry in output["nested_contracts"].items():
        print(f"  {key:18s} I: {[round(v, 4) for v in entry['information_nats']]} "
              f"monotone={entry['information_monotone']} | "
              f"MSE: {[round(v, 5) for v in entry['weighted_mse']]} "
              f"monotone={entry['weighted_mse_monotone']}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
