#!/usr/bin/env python3
"""Read-only, full-trace first-moment check for existing primary-neuron signals only."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = ROOT / "experiments/toyoshima_observable_state/source_manifest.json"
RESULTS_PATH = ROOT / "experiments/toyoshima_observable_state/results.json"
OUT_PATH = Path(__file__).resolve().parent / "preprocessing_moment_check.json"
PRIMARY = ("ASEL", "ASER", "BAGL", "BAGR")
N_FRAMES = 6000
S_Q = N_FRAMES * (N_FRAMES**2 - 1) / 12


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ranges(rows: list[dict], keys: tuple[str, ...]) -> dict:
    output = {}
    for key in keys:
        values = [row[key] for row in rows]
        output[key] = {"min": min(values), "max": max(values)}
    return output


def main() -> None:
    manifest_bytes = MANIFEST_PATH.read_bytes()
    manifest = json.loads(manifest_bytes)
    existing_results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    signal_contract = manifest["processed_signal_contract"]
    if signal_contract["dtype"] != "float32" or signal_contract["orientation"] != "channel_first" or signal_contract["shape_rule"] != "(channel_count, 6000)":
        raise ValueError("Unexpected source-manifest signal contract")
    records = manifest["records"]
    record_ids = [str(row["sample_id"]) for row in records]
    if len(records) != 20 or len(set(record_ids)) != 20:
        raise ValueError("Expected 20 unique source-manifest records")
    channels_template = signal_contract["signal_path_template"]
    labels_template = signal_contract["labels_path_template"]
    pairs: set[tuple[str, str]] = set()
    pair_rows: list[dict] = []
    file_hashes: list[dict] = []
    for record in records:
        sample_id = str(record["sample_id"])
        signal_path = (ROOT / channels_template.format(sample_id=sample_id)).resolve()
        label_path = (ROOT / labels_template.format(sample_id=sample_id)).resolve()
        signal_hash = digest(signal_path)
        label_hash = digest(label_path)
        if signal_hash != record["signal_sha256"] or label_hash != record["labels_sha256"]:
            raise ValueError(f"Current read-only inputs differ from source-manifest hashes for record {sample_id}")
        labels = label_path.read_text(encoding="utf-8").splitlines()
        if len(labels) != int(record["channels"]):
            raise ValueError(f"Label count differs from manifest channel count for record {sample_id}")
        row_index: dict[str, int] = {}
        for neuron in PRIMARY:
            hits = [index for index, label in enumerate(labels) if label.strip() == neuron]
            if len(hits) > 1:
                raise ValueError(f"Duplicate literal primary label {neuron} in record {sample_id}")
            if hits:
                pairs.add((sample_id, neuron))
                row_index[neuron] = hits[0]
        file_hashes.append({"sample_id": sample_id, "signal_sha256": signal_hash, "labels_sha256": label_hash})

        # One immutable mapping at a time; only primary labels in the paired ID file are touched.
        signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        if signal.shape != (int(record["channels"]), N_FRAMES) or signal.dtype != np.dtype("float32") or signal.flags.writeable:
            raise ValueError(f"Mapped signal shape/dtype/writeability mismatch for record {sample_id}")
        for neuron, index in row_index.items():
            trace = signal[index]
            raw_mean = math.fsum(float(trace[t]) for t in range(N_FRAMES)) / N_FRAMES
            if not math.isfinite(raw_mean):
                raise ValueError(f"Nonfinite full-trace mean for {sample_id}/{neuron}")
            raw_std = math.sqrt(math.fsum((float(trace[t]) - raw_mean) ** 2 for t in range(N_FRAMES)) / N_FRAMES)
            if not (math.isfinite(raw_std) and raw_std > 0):
                raise ValueError(f"Nonpositive/nonfinite full-trace SD for {sample_id}/{neuron}")
            q_dot = math.fsum((t - (N_FRAMES - 1) / 2) * float(trace[t]) for t in range(N_FRAMES))
            pair_rows.append({
                "sample_id": sample_id,
                "neuron": neuron,
                "raw_fulltrace_mean": raw_mean,
                "raw_fulltrace_population_sd": raw_std,
                "raw_centered_time_moment": q_dot / math.sqrt(S_Q),
                "normalized_constant_moment": raw_mean / raw_std,
                "normalized_centered_time_moment": q_dot / (raw_std * math.sqrt(S_Q)),
            })
        del signal

    result_channel_rows = existing_results["channel_rows"]
    rows_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in result_channel_rows:
        rows_by_pair[(str(row["record_id"]), row["channel"])].append(row)
    observed_pairs = set()
    nonmissing_rows = []
    for pair, rows in rows_by_pair.items():
        if len(rows) != 2 or {int(row["lag_cycles"]) for row in rows} != {1, 5}:
            raise ValueError(f"Existing observable-state pair does not contain exactly both lag rows: {pair}")
        missing = [row["status"] == "missing_channel_label" for row in rows]
        if missing[0] != missing[1]:
            raise ValueError(f"Existing lag rows disagree on literal label presence for {pair}")
        if not missing[0]:
            observed_pairs.add(pair)
            nonmissing_rows.extend(rows)
    if len(result_channel_rows) != 160 or len(nonmissing_rows) != 130 or len(observed_pairs) != 65 or observed_pairs != pairs:
        raise ValueError("Current paired-ID labels disagree with the existing 160/130 channel-row identity accounting")
    if len(pair_rows) != 65 or {(row["sample_id"], row["neuron"]) for row in pair_rows} != pairs:
        raise ValueError("Mapped moment rows do not match the 65 current primary record×neuron IDs")

    outcome = {
        "schema": "toyoshima_global_preprocessing_moment_check_v1",
        "status": "READ_ONLY_FULLTRACE_MOMENTS_COMPLETED_NO_WINDOW_FEATURES",
        "scope": {
            "arrays_opened_readonly_mmap": True,
            "records_streamed_sequentially": len(records),
            "max_simultaneously_mapped_records": 1,
            "movies_opened": False,
            "window_means_or_contrasts_computed": False,
            "predictions_or_fits_computed": False,
            "primary_labels": list(PRIMARY),
            "observed_record_by_primary_neuron_pairs": len(pair_rows),
            "expected_from_existing_130_lag_rows_divided_by_2": 65,
            "existing_channel_rows": len(result_channel_rows),
            "existing_nonmissing_lag_rows": len(nonmissing_rows),
            "existing_nonmissing_distinct_record_neuron_pairs": len(observed_pairs),
        },
        "input_hashes_sha256": {
            "source_manifest.json": hashlib.sha256(manifest_bytes).hexdigest(),
            "observable_state_results.json": digest(RESULTS_PATH),
            "record_files": file_hashes,
        },
        "definitions": {
            "raw_fulltrace_mean": "sum(Y_t)/N",
            "raw_fulltrace_population_sd": "sqrt(sum((Y_t-mean(Y))^2)/N)",
            "raw_centered_time_moment": "sum(q_t*Y_t)/sqrt(S), q_t=t-(N-1)/2",
            "normalized_constant_moment": "mean(Y)/population_sd(Y)",
            "normalized_centered_time_moment": "sum(q_t*Y_t)/(population_sd(Y)*sqrt(S))",
            "interpretation_boundary": "Descriptive full-trace moments only; no pass threshold and not proof of the actual detrending, centering, filtering, filling, or QC operator.",
        },
        "ranges_across_65_present_record_by_neuron_rows": ranges(pair_rows, (
            "raw_fulltrace_mean",
            "raw_fulltrace_population_sd",
            "raw_centered_time_moment",
            "normalized_constant_moment",
            "normalized_centered_time_moment",
        )),
        "present_record_by_neuron_ids": [{"sample_id": sample_id, "neuron": neuron} for sample_id, neuron in sorted(pairs, key=lambda pair: (int(pair[0]), PRIMARY.index(pair[1])))],
        "note": "Normalized moments are reported descriptively. Small moments would be compatible with removal of constant/linear components but cannot establish that Q was the implemented operator or that residuals are white; non-small moments do not identify which unknown upstream stage caused them.",
    }
    OUT_PATH.write_text(json.dumps(outcome, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"moment_check=completed records={len(records)} present_record_neuron_pairs={len(pair_rows)} expected=65 existing_nonmissing_lag_rows={len(nonmissing_rows)} readonly_mmap=true")
    print(f"result={OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
