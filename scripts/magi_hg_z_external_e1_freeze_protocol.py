"""Freeze the Z-External-E1 (ZAPBench rule-level transfer) protocol JSON."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e1_zapbench_common as e1c


def main() -> int:
    protocol = e1c.build_protocol_dict(repo_root=e1c.REPO_ROOT, cache_dir=e1c.CACHE_DIR)
    file_sha = e1c.write_json_strict(e1c.PROTOCOL_PATH, protocol)
    reloaded = e1c.load_and_verify_protocol(e1c.PROTOCOL_PATH)
    print(f"wrote: {e1c.PROTOCOL_PATH}")
    print(f"file_sha256: {file_sha}")
    print(f"protocol_body_sha256: {reloaded['protocol_body_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
