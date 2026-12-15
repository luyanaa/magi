"""Sealed HNU1-R-Audit runner (G1 session order / G2 causal split / G3 donor dependence / G4 extraction fidelity)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.magi_hg_round import hnu1_r_audit_model as model
    from experiments.magi_hg_round import hnu1_r_score as hrs
else:
    from . import hnu1_r_audit_model as model
    from . import hnu1_r_score as hrs

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/hnu1_r_audit_v1_protocol.json"
PROTOCOL_SHA256 = "052094f5cd50c805c353ae476e7df621c47c2b0282dd93fa89d8e9dd92233c9c"
DEFAULT_CACHE_DIR = Path.home() / "Library/Caches/magi-hg/hnu1-r-schaefer100-v1"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def _require_frozen() -> str:
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__" or len(PROTOCOL_SHA256) != 64:
        raise RuntimeError(
            "HNU1-R-Audit protocol is not frozen; run scripts/magi_hg_hnu1_audit_freeze.py before execution."
        )
    return PROTOCOL_SHA256


def read_protocol() -> dict:
    return json.loads(_pinned(ROOT / PROTOCOL_PATH, _require_frozen()))


def _runtime() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in ("numpy", "scipy")},
    }


def _verify_parents(protocol: dict) -> tuple[dict, dict, dict]:
    parents = protocol["parents"]
    hnu1_parent = parents["hnu1_r_protocol"]
    if hnu1_parent["sha256"] != model.HNU1_PROTOCOL_SHA256:
        raise ValueError("Audit protocol does not pin the frozen HNU1-R protocol SHA-256")
    hnu1_raw = _pinned(ROOT / hnu1_parent["path"], hnu1_parent["sha256"])
    hnu1_protocol = json.loads(hnu1_raw.decode("utf-8"))
    man_parent = parents["hnu1_r_manifest"]
    man_expected = hnu1_protocol["parents"]["hnu1_r_manifest"]["sha256"]
    if man_parent["sha256"] != man_expected:
        raise ValueError("Audit protocol manifest pin disagrees with HNU1-R protocol manifest pin")
    manifest_raw = _pinned(ROOT / man_parent["path"], man_parent["sha256"])
    manifest = json.loads(manifest_raw.decode("utf-8"))
    spec_parent = parents.get("audit_spec")
    if spec_parent is not None:
        _pinned(ROOT / spec_parent["path"], spec_parent["sha256"])
    return hnu1_protocol, manifest, {
        "hnu1_r_protocol": hnu1_parent["sha256"],
        "hnu1_r_manifest": man_parent["sha256"],
        "audit_spec": spec_parent["sha256"] if spec_parent is not None else None,
    }


def _collect_audit_findings(g1: dict, g2: dict, g3: dict, g4: dict) -> list[dict]:
    findings: list[dict] = []
    for sub_key, sub in g2.get("subgates", {}).items():
        for f in sub.get("findings", []):
            findings.append({"gate": f"G2/{sub_key}", **f})
    g4a = g4.get("subgates", {}).get("G4a", {})
    for lim in g4a.get("limitations", []):
        findings.append({"gate": "G4/G4a", "severity": "audit_limitation", **lim})
    g4c = g4.get("subgates", {}).get("G4c", {})
    for f in g4c.get("findings", []):
        findings.append({"gate": "G4/G4c", **f})
    return findings


def execute(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    dry_run: bool = False,
    selftest: bool = False,
) -> dict:
    protocol = read_protocol()
    hnu1_protocol, manifest, parent_hashes = _verify_parents(protocol)
    started = datetime.now(timezone.utc).isoformat()

    if selftest:
        g2 = model.run_g2(protocol, hnu1_protocol)
        result = {
            "schema": "magi_hg.hnu1_r_audit.selftest.v1",
            "selftest": True,
            "protocol_path": PROTOCOL_PATH,
            "protocol_sha256": PROTOCOL_SHA256,
            "parents_sha256": parent_hashes,
            "started_at_utc": started,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "scored": False,
            "retrospective": True,
            "promotion": "none",
            "g2": g2,
        }
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        print(encoded, end="", flush=True)
        return result

    output = ROOT / protocol["artifacts"]["results"]
    if not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")

    g2 = model.run_g2(protocol, hnu1_protocol)
    g1 = model.run_g1(cache_dir, protocol, hnu1_protocol)
    g3 = model.run_g3(cache_dir, protocol, hnu1_protocol)
    g4 = model.run_g4(cache_dir, manifest, protocol, hnu1_protocol)
    gates = model.summarize_gates(g1, g2, g3, g4)
    finished = datetime.now(timezone.utc).isoformat()

    result = {
        "schema": "magi_hg.hnu1_r_audit.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "scored": False,
        "retrospective": True,
        "promotion": "none",
        "parents": parent_hashes,
        "cache_dir": str(cache_dir),
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, model.__file__, hrs.__file__)
        },
        "gate_table": gates,
        "gates": {
            "G1": g1,
            "G2": g2,
            "G3": g3,
            "G4": g4,
        },
        "audit_findings": _collect_audit_findings(g1, g2, g3, g4),
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if not dry_run:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(
            f"[HNU1-R-Audit] G1={gates['statuses']['G1']} G2={gates['statuses']['G2']} "
            f"G3={gates['statuses']['G3']} G4={gates['statuses']['G4']}; archived {output.name}",
            flush=True,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run frozen G2 static + synthetic replay only, print JSON; no archive is written.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full audit without writing the results archive.",
    )
    args = parser.parse_args()
    execute(cache_dir=args.cache_dir, dry_run=bool(args.dry_run), selftest=bool(args.selftest))


if __name__ == "__main__":
    main()
