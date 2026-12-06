#!/usr/bin/env python3
"""Deterministic three-conditioning-set risks from the archived N2-0 covariance.

No trajectories, bootstrap samples, spectrum estimate, or projector fit are
performed. All results use the archived N2-0 legacy-applied-map tap matrix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from n2_0_gaussian_prediction_oracle import (  # noqa: E402
    _assemble_future_blocks,
    _conditional_with_inverse,
    _history_context,
    psd_pseudoinverse,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=(
        ROOT / "results/closure/n2/n2_0_h3a_gaussian_prediction_oracle.json"))
    parser.add_argument("--npz", type=Path, default=(
        ROOT / "results/closure/n2/n2_0_h3a_gaussian_prediction_oracle_arrays.npz"))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "results/closure/n2/n2_0b_history_only_gaussian_oracle.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    archive_json = json.loads(args.json.read_text(encoding="utf-8"))
    contract = archive_json["contract"]
    history = 32
    rtol = float(contract["pinv_rtol_primary"])
    if contract["history_offsets"] != list(range(history + 1)):
        raise ValueError("N2-0 history contract is not offsets 0..32")

    with np.load(args.npz, allow_pickle=False) as archive:
        required = {"lags", "gamma_x", "projector_taps"}
        if not required.issubset(archive.files):
            raise ValueError(f"N2-0 NPZ missing arrays: {sorted(required - set(archive.files))}")
        lags = np.asarray(archive["lags"], dtype=np.int64)
        gamma_x = np.asarray(archive["gamma_x"], dtype=np.float64)
        taps = np.asarray(archive["projector_taps"], dtype=np.float64)
        archived_keys = list(archive.files)
    gamma = {int(lag): gamma_x[i] for i, lag in enumerate(lags)}
    width, components, channels = taps.shape
    if width != int(contract["width"]) or components != int(contract["components"]):
        raise ValueError("archived taps disagree with N2-0 contract")

    context = _history_context(taps, gamma, history, rtol)
    sigma_ff = context["sigma_ff"]
    sigma_hh = sigma_ff[components:, components:]
    inv_hh, _, inv_hh_info = psd_pseudoinverse(sigma_hh, rtol)
    horizon_results = {}
    all_checks_pass = True
    for horizon in contract["horizons"]:
        sigma_yy, sigma_yf = _assemble_future_blocks(taps, gamma, int(horizon), history)
        sigma_yc = sigma_yf[:, :components]
        sigma_yh = sigma_yf[:, components:]
        risk_c_cov = _conditional_with_inverse(sigma_yy, sigma_yc, context["inv00"])
        risk_h_cov = _conditional_with_inverse(sigma_yy, sigma_yh, inv_hh)
        risk_ch_cov = _conditional_with_inverse(sigma_yy, sigma_yf, context["invff"])
        risk_c = float(np.trace(risk_c_cov))
        risk_h = float(np.trace(risk_h_cov))
        risk_ch = float(np.trace(risk_ch_cov))
        delta_e1 = risk_c - risk_h
        delta_nested = risk_c - risk_ch
        delta_current_given_history = risk_h - risk_ch
        identity_error = delta_e1 - (delta_nested - delta_current_given_history)
        numerical_tolerance = 1e-10 * max(1.0, abs(risk_c), abs(risk_h), abs(risk_ch))
        legacy = archive_json["horizon_oracles"][str(horizon)]
        legacy_r_c = float(legacy["R0_current_occurrence"])
        legacy_r_ch = float(legacy["R32_occurrence_history"])
        risk_match_tolerance = 1e-10 * max(1.0, abs(risk_c), abs(risk_ch))
        checks = {
            "decomposition_identity": abs(identity_error) <= numerical_tolerance,
            "nested_gain_current_plus_history_nonnegative": delta_nested >= -numerical_tolerance,
            "nested_increment_current_given_history_nonnegative": (
                delta_current_given_history >= -numerical_tolerance),
            "joint_risk_no_greater_than_current_only": (
                risk_ch <= risk_c + numerical_tolerance),
            "joint_risk_no_greater_than_history_only": (
                risk_ch <= risk_h + numerical_tolerance),
            "current_risk_matches_archived_n2_0": (
                abs(risk_c - legacy_r_c) <= risk_match_tolerance),
            "joint_risk_matches_archived_n2_0": (
                abs(risk_ch - legacy_r_ch) <= risk_match_tolerance),
        }
        all_checks_pass &= all(checks.values())
        horizon_results[str(horizon)] = {
            "conditioning_sets": {
                "R_C": "{Z_t}",
                "R_H": "{Z_{t-1}, ..., Z_{t-32}}",
                "R_CH": "{Z_t, Z_{t-1}, ..., Z_{t-32}}",
                "target": f"archived N2-0 future-only Y_{{t,{horizon}}}",
            },
            "risks": {
                "R_C_current_only": risk_c,
                "R_H_history_only": risk_h,
                "R_CH_current_plus_history": risk_ch,
            },
            "gains": {
                "delta_E1_compatible_R_C_minus_R_H": delta_e1,
                "delta_E1_compatible_fraction_of_R_C": (
                    delta_e1 / risk_c if risk_c > 0.0 else None),
                "delta_nested_R_C_minus_R_CH": delta_nested,
                "delta_current_given_history_R_H_minus_R_CH": (
                    delta_current_given_history),
                "identity_rhs_delta_nested_minus_current_given_history": (
                    delta_nested - delta_current_given_history),
                "identity_absolute_error": float(abs(identity_error)),
            },
            "conditional_covariance_min_eigenvalues": {
                "R_C": float(np.linalg.eigvalsh(risk_c_cov)[0]),
                "R_H": float(np.linalg.eigvalsh(risk_h_cov)[0]),
                "R_CH": float(np.linalg.eigvalsh(risk_ch_cov)[0]),
            },
            "archived_n2_0_reconciliation": {
                "legacy_R_C": legacy_r_c,
                "legacy_R_CH": legacy_r_ch,
                "R_C_abs_error": abs(risk_c - legacy_r_c),
                "R_CH_abs_error": abs(risk_ch - legacy_r_ch),
                "comparison_tolerance": risk_match_tolerance,
            },
            "pseudoinverse": {
                "rtol": rtol,
                "current_only": context["inv00_info"],
                "history_only": inv_hh_info,
                "current_plus_history": context["invff_info"],
            },
            "checks": checks,
        }

    report = {
        "schema": "n2_0b_three_set_exact_gaussian_oracle_v1",
        "status": "complete_deterministic_covariance_calculation" if all_checks_pass else "failed_numeric_gate",
        "scope": "legacy channel-major applied map only; no Monte Carlo, bootstrap, spectrum estimate, projector fit, or trajectory generation",
        "source": {
            "n2_0_json": _path_label(args.json),
            "n2_0_json_sha256": _sha256_file(args.json),
            "n2_0_npz": _path_label(args.npz),
            "n2_0_npz_sha256": _sha256_file(args.npz),
            "npz_array_keys": archived_keys,
            "raw_channels": channels,
            "window_width": width,
            "components": components,
            "covariance_lags": [int(lags[0]), int(lags[-1])],
        },
        "conditioning_contract": {
            "N2_0_legacy_comparison": "R0={Z_t} versus R32={Z_t,...,Z_{t-32}}",
            "N2_0b_E1_compatible_comparison": "R_C={Z_t} versus R_H={Z_{t-1},...,Z_{t-32}}",
            "N2_1_main_statistic_changed": False,
            "primary_pseudoinverse_rtol": rtol,
            "history_offsets_in_joint_context": list(range(history + 1)),
        },
        "decomposition_identity": "R_C - R_H = (R_C - R_CH) - (R_H - R_CH)",
        "horizon_results": horizon_results,
        "all_checks_pass": all_checks_pass,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": _path_label(args.output),
        "all_checks_pass": all_checks_pass,
        "horizons": {
            horizon: values["gains"] for horizon, values in horizon_results.items()
        },
    }, indent=2, sort_keys=True))
    if not all_checks_pass:
        raise SystemExit("one or more deterministic risk identities failed")


if __name__ == "__main__":
    main()
