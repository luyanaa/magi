"""Re-freeze the Z-P0-C3 protocol after a param-store re-extraction.

Reads the current protocol JSON, patches only the store-pinning fields
(per-fish bundle SHA-256 + manifest SHA-256 + re-frozen timestamp) from the
live store, rewrites the file byte-deterministically, prints the new SHA-256,
and updates PROTOCOL_SHA256 inside the runner.

Everything else (parents, clock, slices, model, pinned C1/T5 inputs) is
carried over verbatim.

Usage:
    .venv/bin/python scripts/magi_hg_z_c3_freeze_protocol.py [--store results/magi_hg/z_p0_c2_param_store_v1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "results/magi_hg/z_p0_c3_unified_prob_v1_protocol.json"
RUNNER_PATH = ROOT / "experiments/magi_hg_round/z_p0_c3_unified_prob.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=ROOT / "results/magi_hg/z_p0_c2_param_store_v1")
    args = ap.parse_args()

    store = Path(args.store)
    manifest_raw = (store / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()

    per_fish = {}
    fish_names = list(manifest["fish"])
    for idx_str, entry in manifest["bundles"].items():
        bundle_path = store / entry["file"]
        per_fish[fish_names[int(idx_str)]] = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    if len(per_fish) != 22:
        raise ValueError(f"expected 22 bundles, got {len(per_fish)}")
    protocol = json.loads(PROTOCOL_PATH.read_text())
    ps = protocol["pinned_inputs"]["param_store"]
    old_manifest_sha = ps["manifest_sha256"]
    ps["manifest_sha256"] = manifest_sha
    ps["per_fish_bundle_sha256"] = per_fish
    protocol["created_utc"] = datetime.now(timezone.utc).isoformat()

    text = json.dumps(protocol, indent=1, ensure_ascii=False) + "\n"
    PROTOCOL_PATH.write_text(text)
    new_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()

    runner_src = RUNNER_PATH.read_text()
    new_src, n_sub = re.subn(
        r'PROTOCOL_SHA256 = "[0-9a-f]{64}"',
        f'PROTOCOL_SHA256 = "{new_sha}"',
        runner_src,
    )
    if n_sub != 1:
        raise ValueError(f"PROTOCOL_SHA256 substitution count {n_sub} != 1")
    RUNNER_PATH.write_text(new_src)

    print(f"manifest sha: {old_manifest_sha[:16]}.. -> {manifest_sha[:16]}..")
    print(f"protocol sha256: {new_sha}")
    print("runner PROTOCOL_SHA256 updated")


if __name__ == "__main__":
    main()
