"""Fetch the frozen public Z-map inputs or evaluate the atlas bridge locally."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "results/magi_hg/zmap_v1_protocol.json"
PROTOCOL_SHA256 = "89715fed52d7c427163319f96a346728d9fb35514155c71147645997ad6963b6"
PROTOCOL_COMMIT = "06ddb8b9b5efff16c77a96e8af2380ebddbd0344"
RANGE_BYTES = 96 * 1024**2


def read_protocol() -> dict:
    data = PROTOCOL.read_bytes()
    if sha256(data).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Z-map protocol differs from the independent pre-score commit")
    return json.loads(data)


def _fetch_one(cache: Path, endpoint: str, item: list) -> int:
    relative, asset_id, size, published_md5 = item
    dest = cache / relative
    part = dest.with_suffix(dest.suffix + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != cache / relative or dest.is_symlink() or part.is_symlink():
        raise ValueError(f"Input path must not redirect: {relative}")
    if not dest.exists():
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            raise ValueError(f"Oversize partial file: {relative}")
        while have < size:
            stop = min(have + RANGE_BYTES, size)
            span = f"{have}-{stop-1}"
            expected = f"206\nbytes {span}/{size}"
            with tempfile.NamedTemporaryFile(dir=dest.parent) as chunk:
                for attempt in range(3):
                    # Refresh the short-lived public redirect; never print its signed storage URL.
                    url = endpoint.format(id=asset_id) + f"&request={time.time_ns()}"
                    cmd = ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                           "--connect-timeout", "12", "--max-time", "165", "--range", span,
                           "--max-filesize", str(stop-have), "--output", chunk.name,
                           "--write-out", "%{http_code}\n%header{content-range}\n", url]
                    response = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                              text=True, check=False)
                    header = response.stdout.strip()
                    full_object = have==0 and stop==size and header=="200"
                    if (not response.returncode and (header==expected or full_object)
                            and Path(chunk.name).stat().st_size==stop-have):
                        break
                    if attempt==2:
                        raise OSError(f"Public Borealis range {span} failed for {relative} (curl {response.returncode})")
                    time.sleep(1)
                with part.open("ab") as stream:
                    shutil.copyfileobj(chunk,stream,length=8*1024**2)
            have = stop
    picked = dest if dest.exists() else part
    if picked.stat().st_size != size:
        raise ValueError(f"Byte length does not match Borealis v1.1: {relative}")
    with picked.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != published_md5:
            raise ValueError(f"MD5 does not match Borealis v1.1: {relative}")
    if picked == part:
        part.rename(dest)
    print(f"[Z-map fetch] {relative} verified", flush=True)
    return size


def fetch(cache: Path, source: dict, workers: int) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    pins = source["atlas_assets"] + source["subjects"]
    needed = 0
    for relative, _, size, _ in pins:
        p = cache / relative
        part = p.with_suffix(p.suffix + ".partial")
        if not p.exists():
            needed += max(0, size-(part.stat().st_size if part.exists() else 0))
    if needed + 3*1024**3 > shutil.disk_usage(cache).free:
        raise OSError("Insufficient free space for the pinned recordings plus 3 GiB working headroom")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        nbytes = sum(pool.map(lambda asset: _fetch_one(cache, source["asset_endpoint"], asset), pins))
    print(f"[Z-map fetch] {len(pins)} files; {nbytes} byte total", flush=True)


def execute(cache: Path, protocol: dict) -> None:
    output = ROOT / protocol["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Z-map score archive already exists: {output.name}")
    from . import zmap_alignment, zmap_intake

    started = datetime.now(timezone.utc).isoformat()
    records, panel, evidence = zmap_intake.ingest(cache, protocol)
    analysis = zmap_alignment.run_analysis(records, panel, protocol)
    files = [Path(__file__), Path(zmap_intake.__file__), Path(zmap_alignment.__file__)]
    result = {"schema": "magi_hg.zmap.results.v1", "protocol_commit": PROTOCOL_COMMIT,
              "protocol_sha256": PROTOCOL_SHA256, "started_at_utc": started, "dataset_doi": protocol["source"]["dataset_doi"],
              "dataset_version": protocol["source"]["version"], "geometry_pass": evidence["geometry_pass"],
              "runtime": {"python": sys.version.split()[0], **{n: version(n) for n in ("numpy", "scipy", "h5py")}},
              "runner_sha256": {str(f.resolve().relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files},
              "panel": panel, "evidence": evidence, "analysis": analysis}
    encoded = json.dumps(result, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(f"[Z-map run] {len(records)} fish; geometry={result['geometry_pass']}; archived {protocol['output']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("fetch")
    download.add_argument("--cache", type=Path, required=True)
    download.add_argument("--workers", type=int, choices=range(1,5), default=4)
    sub.add_parser("run").add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    protocol = read_protocol()
    if args.command == "fetch":
        fetch(args.cache.resolve(), protocol["source"], args.workers)
    else:
        execute(args.cache.resolve(strict=True), protocol)


if __name__ == "__main__":
    main()
