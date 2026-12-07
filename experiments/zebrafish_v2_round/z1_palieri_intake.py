"""Cache two public, non-ZAPBench pilots and inventory their clock evidence."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile
import zlib

import fsspec
try:
    import hdf5plugin  # noqa: F401 - registers blosc filter (32001) for Stytra HDF5 logs
except ImportError:
    hdf5plugin = None
import h5py

DOI = "10.5281/zenodo.10281421"
ARCHIVE = "https://zenodo.org/records/10281421/files/Data.zip?download=1"
ARCHIVE_SIZE = 34_216_616_279
PREFIX = "Data/Imaging/lightsheet/long_trials"
# Central-directory byte sizes and CRCs, pinned to the two first long-trial fish.
FISH = {
    "5112020_f0_ok": {
        "metadata.json": ("behavior/184742_metadata.json", 6_879, 1_242_072_064),
        "stimulus.hdf5": ("behavior/184742_stimulus_log.hdf5", 2_115_206, 2_463_364_060),
        "behavior.hdf5": ("behavior/184742_behavior_log.hdf5", 106_373_966, 950_194_899),
        "traces.h5": ("suite2p/combined/traces/exported_5112020_f0_ok.h5", 645_156_456, 2_191_241_657),
    },
    "5112020_f1_ok": {
        "metadata.json": ("behavior/195205_metadata.json", 6_922, 3_241_353_710),
        "stimulus.hdf5": ("behavior/195205_stimulus_log.hdf5", 2_205_298, 2_554_725_762),
        "behavior.hdf5": ("behavior/195205_behavior_log.hdf5", 108_261_546, 4_144_187_747),
        "traces.h5": ("suite2p/combined/traces/exported_5112020_f1_ok.h5", 540_491_472, 1_624_282_404),
    },
}
CHUNK = 4 * 1024**2


def _fingerprint(stream, out=None):
    sha, crc, size = hashlib.sha256(), 0, 0
    while block := stream.read(CHUNK):
        sha.update(block)
        crc = zlib.crc32(block, crc)
        size += len(block)
        if out is not None:
            out.write(block)
    return {"bytes": size, "crc32": crc, "sha256": sha.hexdigest()}


def _entry(archive: ZipFile | None, fish: str, root: Path, name: str, spec: tuple) -> dict:
    member, size, crc = spec
    source_name = f"{PREFIX}/{fish}/{member}"
    dest = root / fish / name
    if dest.is_symlink():
        raise ValueError(f"Not a regular cached member: {dest.name}")
    if dest.exists():
        with dest.open("rb") as src:
            info = _fingerprint(src)
    else:
        if archive is None:
            raise FileNotFoundError(dest)
        published = archive.getinfo(source_name)
        if (published.file_size, published.CRC) != (size, crc):
            raise ValueError(f"Zenodo member differs from pinned metadata: {source_name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        # A short transfer cannot publish a partial HDF5 file.
        with tempfile.NamedTemporaryFile(dir=dest.parent) as staged, archive.open(published) as src:
            info = _fingerprint(src, staged)
            staged.flush()
            if (info["bytes"], info["crc32"]) != (size, crc):
                raise ValueError(f"CRC or size mismatch: {source_name}")
            dest.hardlink_to(staged.name)
        print(f"[Z1 intake] cached {fish}/{name}: {size} bytes", flush=True)
    if (info["bytes"], info["crc32"]) != (size, crc):
        raise ValueError(f"Cached member differs from release: {source_name}")
    return {"member": source_name, **info}


def _inventory(h5: Path) -> dict:
    datasets = {}
    with h5py.File(h5, "r") as handle:
        def record(path, node):
            if not isinstance(node, h5py.Dataset):
                return
            item = {"shape": list(node.shape), "dtype": str(node.dtype)}
            # Column labels, never object/pickle payloads or fluorescence values.
            if path.endswith(("axis0", "_items")) and node.dtype.kind == "S" and node.size <= 256:
                item["columns"] = [e.decode("utf-8") for e in node[()].ravel()]
            datasets[path] = item
        handle.visititems(record)
    return datasets


def _fish(root: Path, fish: str, fetch: bool) -> dict:
    expected = FISH[fish]
    if fetch and not all((root / fish / name).is_file() for name in expected):
        fs = fsspec.filesystem("http", headers={"Cache-Control": "no-cache"})
        with fs.open(ARCHIVE, "rb", size=ARCHIVE_SIZE, block_size=16 * 1024**2,
                     cache_type="readahead") as raw, ZipFile(raw) as archive:
            members = {name: _entry(archive, fish, root, name, spec) for name, spec in expected.items()}
    else:
        members = {name: _entry(None, fish, root, name, spec) for name, spec in expected.items()}
    base = root / fish
    meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    lightsheet = meta["imaging"]["microscope_config"]["lightsheet"]
    return {"release_members": members,
            "metadata_config": {"z_scan_hz": lightsheet["scanning"]["z"]["frequency"],
                                "z_plane_triggering": lightsheet["scanning"]["triggering"],
                                "camera_trigger_mode": lightsheet["camera"]["trigger_mode"],
                                "stytra_camera_hz": meta["camera_params"]["framerate"]},
            "hdf5_inventory": {name: _inventory(base / name) for name in expected if name != "metadata.json"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=len(FISH)) as pool:
        evidence = dict(zip(FISH, pool.map(lambda fish: _fish(args.out, fish, not args.audit_only), FISH), strict=True))
    report = {"schema": "magi_v2.z1_palieri_intake.v1", "doi": DOI, "license": "CC BY 4.0", "archive": ARCHIVE,
              "archive_bytes": ARCHIVE_SIZE, "scope": "clock and array inventory only; no policy scoring", "fish": evidence}
    if args.audit_only:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        (args.out / "intake.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[Z1 intake] {len(evidence)} independent fish; array and clock evidence recorded", flush=True)


if __name__ == "__main__":
    main()
