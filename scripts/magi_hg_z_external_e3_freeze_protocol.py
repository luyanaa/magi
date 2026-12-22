"""Freeze canonical Z-External-E3 protocol JSON."""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e3_zapbench_common as e3c
from experiments.magi_hg_round import z_external_e3_zapbench_runner as e3run


def main() -> int:
    proto = e3c.build_protocol_dict(e3run._code_files_tuple())
    sha = e3c.write_json_strict_atomic(e3c.PROTOCOL_PATH, proto)
    chk = e3c.check_protocol()
    if not chk["ok"]:
        raise RuntimeError(f"Protocol self-check failed: {chk['errors']}")
    print(f"wrote: {e3c.PROTOCOL_PATH}")
    print(f"file_sha256: {sha}")
    print(f"protocol_body_sha256: {chk['protocol_body_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
