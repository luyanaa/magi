"""Acquire and audit only the ZAPBench 20240930 development conditions.

This bounded reader is for the released trace array, not raw LSFM volumes.
It requires numcodecs for auditing sampled stimulus rows; downstream fitting
uses fluorescence only. No option opens the official taxis holdout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

# Keep this copy pinned to the release, independent of optional upstream
# packages and the generic ladder adapter's configurable condition offsets.
CONDITION_OFFSETS = (0, 649, 2422, 3078, 3735, 5047, 5638, 6623, 7279, 7879)
CONDITION_NAMES = ("gain", "dots", "flash", "taxis", "turning", "position",
                   "open loop", "rotation", "dark")
CONDITION_PADDING = 1
CONDITIONS_TRAIN = (0, 1, 2, 4, 5, 6, 7, 8)
CONDITIONS_HOLDOUT = (3,)
ZEBRAFISH_SUBJECT = "zapbench-20240930"

RELEASE = "https://storage.googleapis.com/zapbench-release/volumes/20240930"
UPSTREAM_REVISION = "7347b3b21a3f332e281b774c945f1505dd966abf"
DT_S = 0.9141  # nominal in upstream processing config; paper rounds to 914 ms
SEED = 20261207
TIERS = (64, 256, 1024, 4096)
RANKS = (3, 8, 16, 24, 32, 64)
HORIZON_FRAMES = (5, 15, 30)
RISK_TOL = 0.03
GEN_LIMITS = {"amplitude": 0.15, "spatial_cov": 0.10, "temporal_cov": 0.10}
GEN_LAGS = (1, 5, 10)
TRACE_SHAPE = (7879, 71721)
STIMULUS_SHAPE = (7879, 26)
TILE = 512
TILE_INDICES = (8, 25, 43, 60, 78, 95, 113, 130)
SCHEMA = "magi_v2.z1_input.v1"


@dataclass(frozen=True)
class DevelopmentCondition:
    name: str
    train: np.ndarray
    validation: np.ndarray
    dev_test: np.ndarray


def _condition_table() -> list[dict]:
    rows = []
    for i in CONDITIONS_TRAIN:
        start = CONDITION_OFFSETS[i] + CONDITION_PADDING
        stop = CONDITION_OFFSETS[i + 1] - CONDITION_PADDING
        n = stop - start
        val_end = stop - n // 5
        train_end = val_end - n // 10
        rows.append({
            "index": i, "name": CONDITION_NAMES[i], "file": f"{i:02d}.npy",
            "train": [start, train_end], "validation": [train_end, val_end],
            "dev_test": [val_end, stop],
        })
    return rows


def _channel_ids() -> np.ndarray:
    # Sample the same number from each tile at every tier. No activity ranking.
    rng = np.random.default_rng(SEED)
    return np.column_stack([
        b * TILE + rng.permutation(TILE) for b in TILE_INDICES
    ]).ravel()


def _contract() -> dict:
    held = [{"name": CONDITION_NAMES[i], "frames": list(CONDITION_OFFSETS[i:i + 2])}
            for i in CONDITIONS_HOLDOUT]
    return {
        "schema": SCHEMA, "source": RELEASE, "upstream_revision": UPSTREAM_REVISION,
        "animal": ZEBRAFISH_SUBJECT, "n_animals": 1, "dt_s_nominal": DT_S,
        "information_set": "origin_fluorescence_only_no_stimulus_covariates",
        "seed": SEED, "tiers": list(TIERS), "ranks": list(RANKS),
        "horizon_frames": list(HORIZON_FRAMES), "channel_ids": _channel_ids().tolist(),
        "selection_rule": {"validation_relative_risk_tolerance": RISK_TOL,
                           "generation_max_amplitude_error": GEN_LIMITS["amplitude"],
                           "generation_max_spatial_covariance_error": GEN_LIMITS["spatial_cov"],
                           "generation_max_temporal_covariance_error": GEN_LIMITS["temporal_cov"],
                           "generation_temporal_lags_frames": list(GEN_LAGS)},
        "development_conditions": _condition_table(), "reserved_conditions": held,
    }


def _contract_hash(contract: dict) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def _get(path: str, *, byte_range: tuple[int, int] | None = None) -> bytes:
    # Byte-range ends are exclusive in this script. Requiring 206 protects the
    # holdout even when a chunk straddles the boundary.
    headers = {"Accept-Encoding": "identity", "Cache-Control": "no-cache"}
    if byte_range is not None:
        start, stop = byte_range
        headers["Range"] = f"bytes={start}-{stop - 1}"
    with urlopen(Request(f"{RELEASE}/{path}", headers=headers), timeout=30) as response:
        if byte_range is None:
            return response.read()
        expected = f"bytes {start}-{stop - 1}/{TILE * TILE * 4}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise RuntimeError(f"{path}: expected range response {expected}")
        data = response.read(stop - start + 1)
        if len(data) != stop - start:
            raise RuntimeError(f"{path}: trace range has the wrong byte length")
        return data


def _read_release_metadata() -> tuple[dict, dict, list[str]]:
    traces = json.loads(_get("traces/zarr.json"))
    stimulus = json.loads(_get("stimuli_features/.zarray"))
    raw = json.loads(_get("raw/zarr.json"))
    units = raw["attributes"]["dimension_units"]
    if raw["dimension_names"][-1] != "t" or units[-1] != f"{DT_S} s":
        raise ValueError("Released raw time-axis metadata does not match the Z1 clock")
    if (traces["zarr_format"] != 3 or tuple(traces["shape"]) != TRACE_SHAPE
            or traces["chunk_grid"] != {"name": "regular", "configuration": {"chunk_shape": [TILE, TILE]}}
            or traces["chunk_key_encoding"] != {"name": "default"}
            or traces["data_type"] != "float32"
            or traces["codecs"] != [{"name": "bytes", "configuration": {"endian": "little"}}]):
        raise ValueError("Released trace shape or byte layout changed; audit before acquiring")
    if (stimulus["zarr_format"] != 2 or tuple(stimulus["shape"]) != STIMULUS_SHAPE
            or stimulus["chunks"] != [1, STIMULUS_SHAPE[1]] or stimulus["dtype"] != "<f4"
            or stimulus["dimension_separator"] != "." or stimulus["filters"] is not None):
        raise ValueError("Released stimulus shape or codec layout changed; audit before acquiring")
    return traces, stimulus, units


def _tiles(rows: list[dict], ids: np.ndarray, out: dict[int, np.ndarray]) -> list[tuple]:
    jobs = []
    destinations = [(j, np.flatnonzero(ids // TILE == j)) for j in np.unique(ids // TILE)]
    for row in rows:
        start, stop = row["train"][0], row["dev_test"][1]
        for i in range(start // TILE, (stop - 1) // TILE + 1):
            t0, t1 = max(i * TILE, start), min((i + 1) * TILE, stop)
            for j, cols in destinations:
                jobs.append((i, j, t0 - i * TILE, t1 - i * TILE,
                             out[row["index"]][t0 - start:t1 - start], cols, ids[cols] % TILE))
    return jobs


def _fetch_tile(job: tuple) -> None:
    i, j, lo, hi, dest, cols, local_cols = job
    data = _get(f"traces/c/{i}/{j}", byte_range=(lo * TILE * 4, hi * TILE * 4))
    block = np.frombuffer(data, dtype="<f4").reshape(hi - lo, TILE)
    dest[:, cols] = block[:, local_cols]


def _stimulus_probe(stimulus: dict, row: dict) -> dict:
    from numcodecs import get_codec

    # Metadata does not give column semantics or independently verify TTL
    # alignment. Probe decoded same-index rows, not causal stimulus effects.
    frames = [round((lo + hi - 1) / 2) for lo, hi in
              (row["train"], row["validation"], row["dev_test"])]
    codec = get_codec(stimulus["compressor"])
    values = np.stack([np.frombuffer(codec.decode(_get(f"stimuli_features/{i}.0")),
                                     dtype="<f4") for i in frames])
    if values.shape != (len(frames), STIMULUS_SHAPE[1]) or not np.isfinite(values).all():
        raise ValueError(f"Invalid stimulus feature rows for {row['name']}")
    return {"frames": frames, "nonzero_counts": np.count_nonzero(values, axis=1).tolist()}


def acquire(root: Path) -> dict:
    """Persist only whitelisted frame intervals and a reproducible audit record."""
    if root.exists():
        raise FileExistsError(f"Choose a fresh input directory: {root}")
    contract = _contract()
    traces, stimulus, units = _read_release_metadata()
    rows = contract["development_conditions"]
    ids = np.asarray(contract["channel_ids"])
    out = {row["index"]: np.full((row["dev_test"][1] - row["train"][0], ids.size),
                                 np.nan, dtype=np.float32) for row in rows}
    with ThreadPoolExecutor(max_workers=6) as pool:
        probes = dict(zip((r["name"] for r in rows), pool.map(lambda row: _stimulus_probe(stimulus, row), rows)))
        jobs = _tiles(rows, ids, out)
        for _ in pool.map(_fetch_tile, jobs):
            pass
    summary = {}
    for row in rows:
        block = out[row["index"]]
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite or missing traces for {row['name']}")
        low, high = float(block.min()), float(block.max())
        if low < -0.250001 or high > 1.500001:
            raise ValueError(f"{row['name']}: values outside the official release bound")
        fit = block[:row["train"][1] - row["train"][0]]
        summary[row["name"]] = {"range": [low, high], "n_finite": int(block.size),
                                "array_sha256": hashlib.sha256(block).hexdigest(),
                                "flat_fit_channels": int(np.count_nonzero(np.ptp(fit, axis=0) == 0))}
    payload = {"contract": contract, "contract_sha256": _contract_hash(contract),
               "trace_metadata": traces, "stimulus_metadata": stimulus,
               "raw_axis_units": units,
               "stimulus_probe": probes, "trace_audit": summary,
               "n_http_trace_ranges": len(jobs),
               "trace_bytes_requested": sum((job[3] - job[2]) * TILE * 4 for job in jobs)}
    root.mkdir(parents=True)
    for row in rows:
        np.save(root / row["file"], out[row["index"]], allow_pickle=False)
    (root / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_development(root: Path) -> list[DevelopmentCondition]:
    """Verify the frozen development manifest and the identity of local arrays."""
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    contract = _contract()
    if payload["contract"] != contract or payload["contract_sha256"] != _contract_hash(contract):
        raise ValueError("Input does not match the frozen Z1 development protocol")
    rows = contract["development_conditions"]
    if {p.name for p in root.glob("*.npy")} != {row["file"] for row in rows}:
        raise ValueError("Input directory is not the exact development-only file set")
    result = []
    for row in rows:
        source = root / row["file"]
        if source.is_symlink():
            raise ValueError(f"Not a local Z1 trace file: {source.name}")
        block = np.load(source, mmap_mode="r", allow_pickle=False)
        start, train_end = row["train"]
        val_end, stop = row["validation"][1], row["dev_test"][1]
        if block.shape != (stop - start, TIERS[-1]) or block.dtype != np.float32:
            raise ValueError(f"{row['name']} trace data shape/dtype does not match manifest")
        if hashlib.sha256(block).hexdigest() != payload["trace_audit"][row["name"]]["array_sha256"]:
            raise ValueError(f"{row['name']} trace data digest does not match manifest")
        result.append(DevelopmentCondition(row["name"], block[:train_end - start],
                                           block[train_end - start:val_end - start],
                                           block[val_end - start:]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    payload = acquire(args.out)
    print(f"[Z1.0] {len(payload['trace_audit'])} development conditions, "
          f"{TIERS[-1]} cells, taxis excluded, {payload['trace_bytes_requested'] / 2**20:.1f} MiB; "
          f"protocol {payload['contract_sha256']}")


if __name__ == "__main__":
    main()
