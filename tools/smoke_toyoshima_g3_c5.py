#!/usr/bin/env python3
"""Exercise one frozen G3 C5 path without fitting or rewriting G3 artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (  # noqa: E402
    free_run_report,
    sha256_file,
    verify_protocol,
)
from brain_moe_pinn.tools.eval_toyoshima_spectral_kda import (  # noqa: E402
    _load_frozen_model,
    _load_test_segment,
)


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    drift = report["covariance_drift"]
    return {
        "status": report["status"],
        "lag_frames": report["lag_frames"],
        "requested_lag_s": report["requested_lag_s"],
        "lag_s": report["lag_s"],
        "requested_rollout_steps": report["requested_rollout_steps"],
        "rollout_steps": report["rollout_steps"],
        "trial_interval_count": report["trial_interval_count"],
        "trial_block_count": report["trial_block_count"],
        "excluded_trial_blocks": report["excluded_trial_blocks"],
        "acf_max_lag": report["acf_max_lag"],
        "acf_profile_mse": report["acf_profile_mse"],
        "trial_block_values": report["trial_block_values"],
        "covariance_drift": {
            "status": drift["status"],
            "lag_steps": {
                step: {
                    trial["trial_id"]: {
                        lag: {
                            key: item.get(key)
                            for key in (
                                "status", "lag_frames", "lag_s", "pair_count_train",
                                "pair_count_test", "pair_count_generated",
                                "U_norm_squared", "V_norm_squared", "cross_term",
                                "total_norm_squared", "reconstruction_relative_error",
                            )
                        }
                        for lag, item in trial["lag_covariances"].items()
                    }
                    for trial in drift["trial_blocks"]
                }
                for step in sorted({
                    lag for trial in drift["trial_blocks"]
                    for lag in trial["lag_covariances"]
                }, key=int)
            },
            "uncertainty_unit": drift.get("uncertainty_unit"),
        },
        "occurrence_interval_semantics": report["occurrence_interval_semantics"],
        "uncertainty_unit": report["uncertainty_unit"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path,
        default=ROOT / "results" / "blocker_b" / "g3" / "protocol.json",
    )
    parser.add_argument("--sample-id", default="toyoshima_salt__14")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon-s", type=float, default=2.0)
    parser.add_argument("--model", default="M2_nonlinear_kda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    protocol_path = args.protocol.resolve()
    run_dir = protocol_path.parent
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = verify_protocol(protocol)
    if args.sample_id not in protocol["cohort"]["sample_ids"]:
        raise ValueError(f"sample is outside the frozen G3 cohort: {args.sample_id}")
    horizon_key = next(
        (key for key in protocol["native_lags"][args.sample_id]
         if float(key) == args.horizon_s),
        None,
    )
    if horizon_key is None:
        raise ValueError(f"horizon is outside the frozen G3 grid: {args.horizon_s}")

    manifest_path = run_dir / "models" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") != protocol_sha:
        raise ValueError("model manifest does not match the frozen protocol")
    matches = [
        entry for entry in manifest["models"]
        if entry.get("benchmark") == "finite_h"
        and entry.get("fit_mode") == "finite_h"
        and entry.get("sample_id") == args.sample_id
        and int(entry.get("seed", -1)) == args.seed
        and float(entry.get("requested_horizon_s", -1.0)) == args.horizon_s
        and entry.get("model") == args.model
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one frozen checkpoint, found {len(matches)}")
    entry = matches[0]
    model, metadata = _load_frozen_model(
        run_dir, entry, protocol_sha, benchmark="finite_h", fit_mode="finite_h")

    provenance_path = run_dir / protocol["data"]["provenance_file"]
    if sha256_file(provenance_path) != protocol["data"]["provenance_sha256"]:
        raise ValueError("frozen data-provenance hash mismatch")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    test_path = run_dir / protocol["data"]["test_files"][args.sample_id]
    test_segment = _load_test_segment(
        test_path, protocol["data"]["sha256"]["test"][args.sample_id])
    native = protocol["native_lags"][args.sample_id][horizon_key]
    report = free_run_report(
        model,
        test_segment,
        lag_frames=int(native["native_lag_frames"]),
        horizon_s=args.horizon_s,
        history_count=int(protocol["split"]["history_count"]),
        control_knots=int(protocol["split"]["control_knots"]),
        seed=args.seed + 30011,
        train_lag_covariances=(
            provenance["subjects"][args.sample_id]
            ["c5_train_lag_covariances"][horizon_key]
        ),
    )
    if report.get("status") != "scored" or report["covariance_drift"].get("status") != "scored":
        raise RuntimeError("frozen-checkpoint C5 smoke did not produce scored covariance paths")
    if not np.isfinite(report["acf_profile_mse"]):
        raise RuntimeError("C5 smoke produced a non-finite ACF diagnostic")

    result = {
        "schema": "toyoshima_g3_c5_smoke_v1",
        "status": "passed",
        "smoke_scope": "one existing finite-h checkpoint; no fitting or artifact overwrite",
        "protocol_sha256": protocol_sha,
        "model": {
            "benchmark": entry["benchmark"],
            "sample_id": args.sample_id,
            "subject_id": entry["subject_id"],
            "seed": args.seed,
            "requested_horizon_s": args.horizon_s,
            "kind": args.model,
            "checkpoint": entry["checkpoint"],
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "metadata_sha256": entry["metadata_sha256"],
        },
        "test_segment_sha256": protocol["data"]["sha256"]["test"][args.sample_id],
        "loaded_train_or_calibration_arrays": False,
        "loaded_frozen_training_covariance_summary": True,
        "checkpoint_fit_mode": metadata["fit_mode"],
        "free_run": _summary(report),
    }
    output = args.output.resolve() if args.output else None
    if output is not None:
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"refusing to replace {output}; pass --overwrite")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result["output"] = str(output)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
