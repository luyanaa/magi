"""Acquire a scoring-only ZAPBench panel outside the fitted 4,096 columns."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import zapbench_z1_data as data
else:
    import zapbench_z1_data as data

SEED = 20261280


def panel_ids() -> np.ndarray:
    full_tiles = [j for j in range(data.TRACE_SHAPE[1] // data.TILE) if j not in data.TILE_INDICES]
    tiles = np.asarray(full_tiles)[np.linspace(0, len(full_tiles) - 1, 8, dtype=int)]
    rng = np.random.default_rng(SEED)
    return np.concatenate([j * data.TILE + np.sort(rng.choice(data.TILE, 64, replace=False)) for j in tiles])


def _contract() -> dict:
    return {"schema": "magi_v2.z1_audit_probe_panel.v1", "source": data.RELEASE,
            "seed": SEED, "trace_ids": panel_ids().tolist(),
            "development_contract_sha256": data._contract_hash(data._contract())}


def acquire(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Independent probe cache already exists: {path}")
    data._read_release_metadata()  # check codecs before computing byte ranges
    contract = _contract()
    ids = np.asarray(contract["trace_ids"])
    rows = data._condition_table()
    blocks = {row["index"]: np.empty((row["dev_test"][1] - row["train"][0], len(ids)), dtype=np.float32)
              for row in rows}
    jobs = data._tiles(rows, ids, blocks)
    reserved = [held["frames"] for held in data._contract()["reserved_conditions"]]
    for t, _, lo, hi, *_ in jobs:
        start, stop = t * data.TILE + lo, t * data.TILE + hi
        if any(start < b and stop > a for a, b in reserved):
            raise ValueError("Probe request overlaps a reserved condition")
    print(f"[Z1 probes] frozen {len(ids)} columns; fetching {len(jobs)} development-only ranges", flush=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        for _ in workers.map(data._fetch_tile, jobs):
            pass
    samples = {row["file"][:-4]: blocks[row["index"]] for row in rows}
    if not all(np.isfinite(block).all() for block in samples.values()):
        raise ValueError("Nonfinite fluorescence in the independent probe panel")
    digests = {key: hashlib.sha256(block).hexdigest() for key, block in samples.items()}
    with path.open("xb") as stream:
        np.savez(stream, manifest=json.dumps({"contract": contract, "array_sha256": digests}), **samples)
    print(f"[Z1 probes] saved {path.name}; reserved data not fetched", flush=True)


def load(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    if path.is_symlink():
        raise ValueError("Independent probe cache must be a local regular file")
    with np.load(path, allow_pickle=False) as cache:
        rows = data._condition_table()
        keys = {row["file"][:-4] for row in rows}
        if set(cache.files) != keys | {"manifest"}:
            raise ValueError("Independent probe cache is not the exact development-only set")
        manifest = json.loads(cache["manifest"].item())
        contract = _contract()
        if manifest["contract"] != contract or set(manifest["array_sha256"]) != keys:
            raise ValueError("Independent probe panel differs from the frozen contract")
        samples = {}
        for row in rows:
            key = row["file"][:-4]
            block = cache[key]
            n = row["dev_test"][1] - row["train"][0]
            if (block.shape != (n, len(contract["trace_ids"])) or block.dtype != np.float32
                    or hashlib.sha256(block).hexdigest() != manifest["array_sha256"][key]):
                raise ValueError(f"Invalid independent probe data for {row['name']}")
            samples[row["name"]] = block
    return samples, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    acquire(parser.parse_args().out)


if __name__ == "__main__":
    main()
