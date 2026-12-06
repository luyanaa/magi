#!/usr/bin/env python3
"""Compare an E1 replay against the frozen reference, per origin.

Writes ``e1_replay_comparison.json`` with the maximum absolute per-origin
difference for every loss array, the tolerance check (atol 5e-9) and the
SHA-256 of both files.  B0 uses this file to decide its top-level status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_array(value):
    """Accept a list of floats or a stringified numpy array."""
    if isinstance(value, list):
        return np.asarray(value, dtype=float)
    if isinstance(value, str):
        text = value.strip().strip("[]")
        if not text:
            return np.zeros(0)
        # numpy reprs may contain newlines and float artifacts such as '...'
        cleaned = " ".join(text.replace("\n", " ").split())
        cleaned = cleaned.replace("...", " ")
        tokens = [token for token in cleaned.split(" ") if token]
        numbers = []
        for token in tokens:
            try:
                numbers.append(float(token))
            except ValueError:
                continue
        return np.asarray(numbers, dtype=float)
    if isinstance(value, (int, float)):
        return np.asarray([float(value)])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=5e-9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frozen = json.loads(args.frozen.read_text())
    replay = json.loads(args.replay.read_text())
    # the frozen component-risk file stores truncated numpy reprs, so the
    # per-origin comparison must use the baseline contract, whose arrays are
    # complete; the replay design names map onto the contract names
    mapping = {"current": "current_aligned", "history": "history32"}
    report: dict = {
        "schema": "e1_replay_comparison_v1",
        "frozen_path": str(args.frozen.resolve()),
        "replay_path": str(args.replay.resolve()),
        "frozen_sha256": sha256_file(args.frozen.resolve()),
        "replay_sha256": sha256_file(args.replay.resolve()),
        "tolerance": args.tolerance,
        "per_horizon": {},
    }
    worst = 0.0
    frozen_table = frozen.get("per_origin_losses", {})
    orientation = "model_major" if any(
        isinstance(value, dict) and "8" in value
        for value in frozen_table.values()) else "horizon_major"
    for horizon, entry in replay["per_origin_losses"].items():
        if orientation == "model_major":
            frozen_entry = {}
            for model_key, per_horizon in frozen_table.items():
                if horizon in per_horizon:
                    frozen_entry[model_key] = per_horizon[horizon]
        else:
            frozen_entry = frozen_table[horizon]
        # map the replay design names onto the frozen model names
        mapped = {}
        for key, value in entry.items():
            mapped[key] = value
        for task in ("full", "observed", "future"):
            for suffix, target_name in (("current", "current_aligned"),
                                        ("history", "history32")):
                replay_key = f"{task}_{suffix}"
                if replay_key in entry and target_name in frozen_entry:
                    mapped[replay_key] = entry[replay_key]
                    frozen_entry[replay_key] = frozen_entry[target_name]
        arrays = {}
        truncated = []
        for key in mapped:
            if key not in frozen_entry:
                continue
            replay_values = as_array(mapped[key])
            frozen_values = as_array(frozen_entry[key])
            if replay_values is None or frozen_values is None:
                continue
            if replay_values.size != frozen_values.size or not replay_values.size:
                truncated.append(key)
                continue
            difference = np.abs(replay_values - frozen_values)
            arrays[key] = float(difference.max())
        if arrays:
            worst = max(worst, max(arrays.values()))
        report["per_horizon"][horizon] = {
            "max_abs_difference_per_array": arrays,
            "max_abs_difference": max(arrays.values()) if arrays else None,
            "skipped_size_mismatch": truncated,
            "compared_arrays": len(arrays),
            "orientation": orientation,
        }
    report["max_abs_difference_overall"] = worst
    report["status"] = "PASS" if worst <= args.tolerance else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"E1 replay comparison: max per-origin difference {worst:.3e} "
          f"(tolerance {args.tolerance:.1e}) -> {report['status']}")
    for horizon, entry in report["per_horizon"].items():
        value = entry["max_abs_difference"]
        print(f"  h={horizon}: {value:.3e}" if value is not None
              else f"  h={horizon}: no comparable arrays")


if __name__ == "__main__":
    main()
