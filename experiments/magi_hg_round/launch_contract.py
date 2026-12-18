"""Immutable inputs and exclusive output for the MAGI-HG longitudinal launch."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/longitudinal_launch_v1_protocol.json"
PROTOCOL_SHA256 = "ff973c746cf66844847462b05ef1180eac0fa567a23161db72098def8d647e61"
PROTOCOL_COMMIT = "874a674d3bb587a8ab357b3db96a283a461c40e3"


def pinned_json(pin: dict) -> dict:
    raw = (ROOT / pin["path"]).read_bytes()
    if sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"Input differs from the frozen launch: {pin['path']}")
    return json.loads(raw)


def load_protocol() -> dict:
    return pinned_json({"path": PROTOCOL_PATH, "sha256": PROTOCOL_SHA256})


def write_artifact(protocol: dict, lane: str, payload: dict) -> Path:
    path = ROOT / protocol["artifacts"][lane]
    data = {**payload, "protocol_sha256": PROTOCOL_SHA256, "protocol_commit": PROTOCOL_COMMIT}
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(encoded)
    return path
