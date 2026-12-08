"""Execute two independent, prelocked Z1-S development closure analyses."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

from . import z1_s_closure_bounds as bounds, z1_s_closure_dev as dev

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "results/magi_v2/z1_s_closure_v1_protocol.json"
PROTOCOL_SHA256 = "7ecc47de107faacfed45b6deb9729d5c11ea919c11efdc1d29b700905610662a"


def _pinned_json(file: Path, expected: str) -> dict:
    data = file.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence lock mismatch: {file.name}")
    return json.loads(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("dev").add_argument("--cache", type=Path, required=True)
    commands.add_parser("bounds")
    args = parser.parse_args()
    protocol = _pinned_json(PROTOCOL, PROTOCOL_SHA256)
    dest = ROOT / protocol["outputs"][args.action]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked v2 closure result: {dest.name}")
    sources = protocol["sources"]
    for rel, expected in sources["code_sha256"].items():
        if sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Inherited v2 code differs from the lock: {rel}")

    def pin(key):
        source = sources[key]
        return _pinned_json(ROOT / source["path"], source["sha256"])

    before = datetime.now(timezone.utc).isoformat()
    fault = pin("fault_protocol")
    packages = ("numpy", "scipy")
    if args.action == "dev":
        prior = pin("dev_isolation")
        if set(prior["fish"]) != set(protocol["dev"]["fish"]) or prior["unavailable_raw_invariance_checks_passed"] != 16:
            raise ValueError("Expected original development isolation witness differs")
        result = dev.run(args.cache, protocol["dev"], pin("dev_traces"), fault, protocol["acceptance"]["real_step_abs_tol"])
        packages += ("h5py", "hdf5plugin")
    else:
        result = bounds.run(fault, pin("fault_archive"), protocol["tight"])
    files = tuple(Path(p).resolve() for p in (__file__, bounds.__file__, dev.__file__))
    record = {"schema": f"magi_v2.z1_s_closure.{args.action}.results.v1", "protocol_sha256": PROTOCOL_SHA256,
              "started_at_utc": before, "versions": {"python": sys.version.split()[0], **{k:version(k) for k in packages}},
              "runner_sha256": {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files},
              **result}
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"[Z1-S closure {args.action}] pass; {dest.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
