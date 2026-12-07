"""Blind 6-fish Zenodo intake & Gate 1/2 metadata/HDF5 audit (Palieri 10.5281/zenodo.10281421).

Strictly reads ONLY the 6 untouched `temperature`-modality fish:
  - long_trials/6112020_f2_ok
  - short_trials/fish_0 .. fish_4 (imaging/temperature + behavior/temp)

Never unpickles `rois` or touches `short_trials/*/imaging/salt/` or ZAPBench `taxis`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request
import zipfile
import zlib

try:
    import hdf5plugin  # noqa: F401
except ImportError:  # pragma: no cover
    hdf5plugin = None

import fsspec
import h5py
import numpy as np

DOI = "10.5281/zenodo.10281421"
ARCHIVE = "https://zenodo.org/records/10281421/files/Data.zip?download=1"
ARCHIVE_SIZE = 34_216_616_279
DEFAULT_OUT = Path("/Users/yanlu/Library/Caches/magi-zebrafish-crossfish/palieri-10281421-blind6")

DEV_FISH_IDS = {"201105_f2", "201105_f3"}
DEV_SESSION_IDS = {"184742", "195205"}
GATE1_MIN_ROIS = 4608

BLIND6_SPECS: tuple[dict[str, Any], ...] = (
    {
        "fish_key": "6112020_f2_ok",
        "trial_type": "long_trials",
        "modality": "temperature",
        "trace_member": (
            "Data/Imaging/lightsheet/long_trials/6112020_f2_ok/"
            "suite2p/combined/traces/exported_6112020_f2_ok.h5"
        ),
        "expected_bytes": 675_532_320,
        "expected_crc32": 459_182_451,
        "metadata_prefix": "Data/Imaging/lightsheet/long_trials/6112020_f2_ok/behavior/",
        "metadata_suffix": "_metadata.json",
    },
    {
        "fish_key": "short_fish_0",
        "trial_type": "short_trials",
        "modality": "temperature",
        "trace_member": "Data/Imaging/lightsheet/short_trials/fish_0/imaging/temperature/traces.h5",
        "expected_bytes": 423_054_351,
        "expected_crc32": 2_435_282_633,
        "metadata_prefix": "Data/Imaging/lightsheet/short_trials/fish_0/behavior/temp/",
        "metadata_suffix": "_metadata.json",
    },
    {
        "fish_key": "short_fish_1",
        "trial_type": "short_trials",
        "modality": "temperature",
        "trace_member": "Data/Imaging/lightsheet/short_trials/fish_1/imaging/temperature/traces.h5",
        "expected_bytes": 455_331_889,
        "expected_crc32": 344_589_112,
        "metadata_prefix": "Data/Imaging/lightsheet/short_trials/fish_1/behavior/temperature/",
        "metadata_suffix": "_metadata.json",
    },
    {
        "fish_key": "short_fish_2",
        "trial_type": "short_trials",
        "modality": "temperature",
        "trace_member": "Data/Imaging/lightsheet/short_trials/fish_2/imaging/temperature/traces.h5",
        "expected_bytes": 375_555_731,
        "expected_crc32": 1_330_274_875,
        "metadata_prefix": "Data/Imaging/lightsheet/short_trials/fish_2/behavior/temp/",
        "metadata_suffix": "_metadata.json",
    },
    {
        "fish_key": "short_fish_3",
        "trial_type": "short_trials",
        "modality": "temperature",
        "trace_member": "Data/Imaging/lightsheet/short_trials/fish_3/imaging/temperature/traces.h5",
        "expected_bytes": 564_678_734,
        "expected_crc32": 1_324_978_460,
        "metadata_prefix": "Data/Imaging/lightsheet/short_trials/fish_3/behavior/temp/",
        "metadata_suffix": "_metadata.json",
    },
    {
        "fish_key": "short_fish_4",
        "trial_type": "short_trials",
        "modality": "temperature",
        "trace_member": "Data/Imaging/lightsheet/short_trials/fish_4/imaging/temperature/traces.h5",
        "expected_bytes": 401_877_547,
        "expected_crc32": 2_055_107_652,
        "metadata_prefix": "Data/Imaging/lightsheet/short_trials/fish_4/behavior/temp/",
        "metadata_suffix": "_metadata.json",
    },
)


def _open_remote_zip() -> tuple[Any, zipfile.ZipFile]:
    """Open an independent HTTP range-backed ZipFile handle using proven large-block readahead."""
    fs = fsspec.filesystem("http", headers={"Cache-Control": "no-cache"})
    fh = fs.open(
        ARCHIVE,
        "rb",
        size=ARCHIVE_SIZE,
        block_size=16 * 1024**2,
        cache_type="readahead",
    )
    zf = zipfile.ZipFile(fh)
    return fh, zf


def _file_fingerprint(path: Path) -> dict[str, Any]:
    """Compute byte count, unsigned CRC32, and SHA-256 of a local file."""
    sha = hashlib.sha256()
    crc = 0
    total = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            total += len(chunk)
            crc = zlib.crc32(chunk, crc)
            sha.update(chunk)
    return {
        "bytes": total,
        "crc32": crc & 0xFFFFFFFF,
        "sha256": sha.hexdigest(),
    }


def _resolve_member_range(raw_fh: Any, info: zipfile.ZipInfo) -> dict[str, Any]:
    """Read local ZIP header to resolve exact compressed payload byte range."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise RuntimeError(
            f"Unsupported ZIP compression type {info.compress_type} for {info.filename}"
        )
    raw_fh.seek(info.header_offset)
    hdr = raw_fh.read(30)
    if len(hdr) != 30 or hdr[:4] != b"PK\x03\x04":
        raise RuntimeError(
            f"Invalid local ZIP header at offset {info.header_offset} for {info.filename}"
        )
    fname_len, extra_len = struct.unpack("<HH", hdr[26:30])
    data_offset = int(info.header_offset) + 30 + int(fname_len) + int(extra_len)
    return {
        "data_offset": data_offset,
        "compress_size": int(info.compress_size),
        "compress_type": int(info.compress_type),
        "file_size": int(info.file_size),
        "crc32": int(info.CRC) & 0xFFFFFFFF,
    }


def _discover_zip_entries(raw_fh: Any, zf: zipfile.ZipFile) -> list[dict[str, Any]]:
    """Resolve and verify all 6 blind fish trace and metadata entries and byte ranges."""
    infos = zf.infolist()
    resolved: list[dict[str, Any]] = []
    for spec in BLIND6_SPECS:
        t_info = zf.getinfo(spec["trace_member"])
        if t_info.file_size != spec["expected_bytes"] or t_info.CRC != spec["expected_crc32"]:
            raise RuntimeError(
                f"Pinned trace mismatch for {spec['fish_key']}: "
                f"size={t_info.file_size} (expected {spec['expected_bytes']}), "
                f"crc={t_info.CRC} (expected {spec['expected_crc32']})"
            )
        meta_matches = [
            info
            for info in infos
            if info.filename.startswith(spec["metadata_prefix"])
            and info.filename.endswith(spec["metadata_suffix"])
        ]
        if len(meta_matches) != 1:
            raise RuntimeError(
                f"Expected exactly 1 metadata JSON for {spec['fish_key']}, "
                f"found {[m.filename for m in meta_matches]}"
            )
        m_info = meta_matches[0]
        trace_range = _resolve_member_range(raw_fh, t_info)
        resolved.append(
            {
                **spec,
                "metadata_member": m_info.filename,
                "metadata_bytes": m_info.file_size,
                "metadata_crc32": m_info.CRC,
                "trace_range": trace_range,
            }
        )
    return resolved


def _download_zip_payload(
    fish_key: str,
    range_info: dict[str, Any],
    dest: Path,
    max_retries: int = 12,
) -> dict[str, Any]:
    """Download a contiguous compressed ZIP payload via byte-resumable HTTP Range requests."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = int(range_info["file_size"])
    expected_crc32 = int(range_info["crc32"]) & 0xFFFFFFFF
    compress_size = int(range_info["compress_size"])
    compress_type = int(range_info["compress_type"])
    data_offset = int(range_info["data_offset"])

    if compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise RuntimeError(f"Unsupported ZIP compression type {compress_type} for {fish_key}")

    if dest.exists():
        fp = _file_fingerprint(dest)
        if fp["bytes"] == expected_bytes and fp["crc32"] == expected_crc32:
            return {**fp, "status": "cached"}

    raw_part = dest.parent / ".traces.raw.part"
    h5_part = dest.parent / ".traces.h5.part"
    mib = 1024 * 1024

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        have = raw_part.stat().st_size if raw_part.exists() else 0
        if have > compress_size:
            raw_part.unlink(missing_ok=True)
            have = 0
        if have == compress_size:
            break

        range_start = data_offset + have
        range_end = data_offset + compress_size - 1
        req = urllib.request.Request(
            ARCHIVE,
            headers={
                "Range": f"bytes={range_start}-{range_end}",
                "Cache-Control": "no-cache",
                "User-Agent": "magi-zebrafish-intake/1.0",
            },
        )
        next_report = ((have // (50 * mib)) + 1) * (50 * mib)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206 Partial Content for {fish_key}, got {resp.status}"
                    )
                cr = resp.headers.get("Content-Range")
                if cr and cr.startswith("bytes "):
                    cr_start = int(cr[6:].split("-", 1)[0])
                    if cr_start != range_start:
                        raise RuntimeError(
                            f"Content-Range start mismatch for {fish_key}: "
                            f"{cr_start} != {range_start}"
                        )
                mode = "ab" if have > 0 else "wb"
                with raw_part.open(mode) as out_f:
                    written_since_flush = 0
                    while have < compress_size:
                        to_read = min(mib, compress_size - have)
                        chunk = resp.read(to_read)
                        if not chunk:
                            raise EOFError(
                                f"Short read for {fish_key}: {have}/{compress_size} bytes"
                            )
                        out_f.write(chunk)
                        have += len(chunk)
                        written_since_flush += len(chunk)
                        if written_since_flush >= 16 * mib:
                            out_f.flush()
                            written_since_flush = 0
                        if have >= next_report or have == compress_size:
                            pct = 100.0 * have / max(1, compress_size)
                            print(
                                f"[Z3 intake] {fish_key}: {have / mib:.1f}/{compress_size / mib:.1f} MiB ({pct:.1f}%)",
                                flush=True,
                            )
                            next_report = ((have // (50 * mib)) + 1) * (50 * mib)
                    out_f.flush()
            if have == compress_size:
                break
        except urllib.error.HTTPError as exc:
            last_err = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                wait_s = min(60.0, float(retry_after)) if retry_after else min(60.0, 5.0 * attempt)
            except ValueError:
                wait_s = min(60.0, 5.0 * attempt)
            print(
                f"[Z3 intake] {fish_key}: HTTP {exc.code} at {have / mib:.1f} MiB (attempt {attempt}/{max_retries}); retry in {wait_s:.0f}s",
                flush=True,
            )
            if attempt < max_retries:
                time.sleep(wait_s)
        except (urllib.error.URLError, TimeoutError, EOFError, OSError) as exc:
            last_err = exc
            wait_s = min(60.0, 5.0 * attempt)
            print(
                f"[Z3 intake] {fish_key}: {type(exc).__name__} at {have / mib:.1f} MiB (attempt {attempt}/{max_retries}); retry in {wait_s:.0f}s",
                flush=True,
            )
            if attempt < max_retries:
                time.sleep(wait_s)

    final_have = raw_part.stat().st_size if raw_part.exists() else 0
    if final_have != compress_size:
        raise RuntimeError(
            f"Incomplete compressed payload for {fish_key} after {max_retries} attempts: "
            f"{final_have}/{compress_size} bytes (last_err={last_err})"
        )

    if compress_type == zipfile.ZIP_STORED:
        fp = _file_fingerprint(raw_part)
        if fp["bytes"] != expected_bytes or fp["crc32"] != expected_crc32:
            raw_part.unlink(missing_ok=True)
            raise RuntimeError(
                f"STORED payload CRC/size mismatch for {fish_key}: {fp} vs ({expected_bytes}, {expected_crc32})"
            )
        os.replace(raw_part, dest)
        return {**fp, "status": "downloaded"}

    # ZIP_DEFLATED: stream-decompress into temporary .traces.h5.part while computing SHA-256 + CRC32.
    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
    sha = hashlib.sha256()
    crc = 0
    total = 0
    try:
        with raw_part.open("rb") as src_f, h5_part.open("wb") as dst_f:
            for comp_chunk in iter(lambda: src_f.read(4 * mib), b""):
                out_chunk = decomp.decompress(comp_chunk)
                if out_chunk:
                    dst_f.write(out_chunk)
                    total += len(out_chunk)
                    crc = zlib.crc32(out_chunk, crc)
                    sha.update(out_chunk)
            tail = decomp.flush()
            if tail:
                dst_f.write(tail)
                total += len(tail)
                crc = zlib.crc32(tail, crc)
                sha.update(tail)
        crc_u32 = crc & 0xFFFFFFFF
        if total != expected_bytes or crc_u32 != expected_crc32:
            raise RuntimeError(
                f"DEFLATED payload CRC/size mismatch for {fish_key}: "
                f"bytes={total}/{expected_bytes}, crc32={crc_u32}/{expected_crc32}"
            )
        os.replace(h5_part, dest)
        raw_part.unlink(missing_ok=True)
    except Exception:
        h5_part.unlink(missing_ok=True)
        raise
    return {
        "bytes": total,
        "crc32": crc_u32,
        "sha256": sha.hexdigest(),
        "status": "downloaded",
    }


def _download_member(
    member: str,
    dest: Path,
    expected_bytes: int,
    expected_crc32: int,
    retries: int = 3,
    backoff_s: float = 5.0,
) -> dict[str, Any]:
    """Download one ZIP member atomically with resume-skip and CRC32 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        fp = _file_fingerprint(dest)
        if fp["bytes"] == expected_bytes and fp["crc32"] == expected_crc32:
            return {**fp, "status": "cached"}

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_path: Path | None = None
        fh = None
        zf = None
        try:
            fh, zf = _open_remote_zip()
            with zf.open(member, "r") as src, tempfile.NamedTemporaryFile(
                dir=dest.parent, prefix=".tmp_", suffix=".part", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                sha = hashlib.sha256()
                crc = 0
                total = 0
                for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    tmp.write(chunk)
                    total += len(chunk)
                    crc = zlib.crc32(chunk, crc)
                    sha.update(chunk)
            crc_u32 = crc & 0xFFFFFFFF
            if total != expected_bytes or crc_u32 != expected_crc32:
                raise RuntimeError(
                    f"Download integrity mismatch for {member}: "
                    f"bytes={total}/{expected_bytes}, crc32={crc_u32}/{expected_crc32}"
                )
            os.replace(tmp_path, dest)
            tmp_path = None
            return {
                "bytes": total,
                "crc32": crc_u32,
                "sha256": sha.hexdigest(),
                "status": "downloaded",
            }
        except Exception as exc:  # pragma: no cover - network retry path
            last_err = exc
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(backoff_s * attempt)
        finally:
            if zf is not None:
                zf.close()
            if fh is not None:
                fh.close()
    raise RuntimeError(f"Failed to fetch {member} after {retries} attempts: {last_err}")


def _extract_datetime(ts: Any) -> datetime | None:
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None
    return None


def _find_first_key(obj: Any, target_keys: tuple[str, ...]) -> Any:
    """Breadth-first recursive lookup for common Stytra metadata keys."""
    queue: list[Any] = [obj]
    while queue:
        cur = queue.pop(0)
        if isinstance(cur, dict):
            for k in target_keys:
                if k in cur and cur[k] is not None:
                    return cur[k]
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    queue.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    queue.append(v)
    return None


def parse_stytra_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract animal/session identity, timing, and microscope clock metadata."""
    general = raw.get("general", {}) if isinstance(raw.get("general"), dict) else {}
    animal = general.get("animal", {}) if isinstance(general.get("animal"), dict) else {}
    fish_id = animal.get("id") or _find_first_key(raw, ("animal_id", "fish_id"))
    session_id = general.get("session_id") or _find_first_key(raw, ("session_id",))
    setup_name = general.get("setup_name") or _find_first_key(raw, ("setup_name",))

    t_start_raw = general.get("t_protocol_start") or _find_first_key(raw, ("t_protocol_start",))
    t_end_raw = general.get("t_protocol_end") or _find_first_key(raw, ("t_protocol_end",))
    t_start = _extract_datetime(t_start_raw)
    t_end = _extract_datetime(t_end_raw)
    duration_s = (t_end - t_start).total_seconds() if (t_start and t_end) else None

    imaging = raw.get("imaging", {}) if isinstance(raw.get("imaging"), dict) else {}
    micro = imaging.get("microscope_config", {}) if isinstance(imaging.get("microscope_config"), dict) else {}
    lightsheet = micro.get("lightsheet", {}) if isinstance(micro.get("lightsheet"), dict) else {}
    scanning = lightsheet.get("scanning", {}) if isinstance(lightsheet.get("scanning"), dict) else {}
    scan_z = scanning.get("z", {}) if isinstance(scanning.get("z"), dict) else {}
    scan_trig = scanning.get("triggering", {}) if isinstance(scanning.get("triggering"), dict) else {}
    z_piezo = micro.get("z_piezo", {}) if isinstance(micro.get("z_piezo"), dict) else {}
    camera = micro.get("camera", {}) if isinstance(micro.get("camera"), dict) else {}

    z_scan_hz = (
        scan_z.get("frequency")
        or z_piezo.get("frequency")
        or z_piezo.get("scan_frequency")
        or _find_first_key(imaging, ("z_scan_hz", "volume_rate"))
    )
    if z_scan_hz is not None and float(z_scan_hz) <= 0.0:
        z_scan_hz = None
    dt_s = (1.0 / float(z_scan_hz)) if z_scan_hz else None
    n_planes = (
        scan_trig.get("n_planes")
        or z_piezo.get("n_planes")
        or _find_first_key(imaging, ("n_planes",))
    )
    acq_date = t_start.date().isoformat() if t_start else None

    stimulus = raw.get("stimulus", {}) if isinstance(raw.get("stimulus"), dict) else {}
    stim_log = stimulus.get("log")
    n_stim_events = len(stim_log) if isinstance(stim_log, list) else None

    return {
        "top_level_keys": sorted(raw.keys()),
        "fish_id": str(fish_id) if fish_id is not None else None,
        "acquisition_date": acq_date,
        "session_id": str(session_id) if session_id is not None else None,
        "setup_name": str(setup_name) if setup_name is not None else None,
        "t_protocol_start": t_start_raw,
        "t_protocol_end": t_end_raw,
        "duration_s": duration_s,
        "z_scan_hz": float(z_scan_hz) if z_scan_hz is not None else None,
        "dt_s": dt_s,
        "n_planes": int(n_planes) if n_planes is not None else None,
        "camera_keys": sorted(camera.keys()) if camera else [],
        "microscope_config": micro if micro else None,
        "n_stim_events": n_stim_events,
        "is_dev_fish_overlap": (str(fish_id) in DEV_FISH_IDS) if fish_id is not None else None,
    }


def _safe_attrs(attrs: h5py.AttributeManager) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in attrs.items():
        if isinstance(v, (bytes, bytearray)):
            out[str(k)] = v.decode("utf-8", errors="replace")[:200]
        elif isinstance(v, np.generic):
            out[str(k)] = v.item()
        elif isinstance(v, (str, int, float, bool)):
            out[str(k)] = v
        elif isinstance(v, np.ndarray) and v.size <= 16:
            out[str(k)] = v.tolist()
        else:
            out[str(k)] = f"<{type(v).__name__}>"
    return out


def _choose_trace_dataset(datasets: list[dict[str, Any]]) -> str:
    """Select the primary 2D numeric fluorescence dataset safely without reading `rois`."""
    candidates = [
        d
        for d in datasets
        if d["ndim"] == 2 and d["dtype_kind"] in ("f", "i", "u") and "roi" not in d["path"].lower()
    ]
    if not candidates:
        raise RuntimeError(f"No 2D numeric trace dataset found in HDF5 datasets: {datasets}")
    for preferred in ("traces", "/traces", "data/traces", "/data/traces"):
        for c in candidates:
            if c["path"].lstrip("/") == preferred.lstrip("/"):
                return c["path"]
    # Fall back to the largest 2D numeric dataset.
    candidates.sort(key=lambda d: int(np.prod(d["shape"])), reverse=True)
    return candidates[0]["path"]


def _infer_orientation(
    shape: tuple[int, int], duration_s: float | None, z_scan_hz: float | None
) -> dict[str, Any]:
    """Infer whether axis 0 or axis 1 is time using metadata clock duration when available."""
    d0, d1 = int(shape[0]), int(shape[1])
    expected_frames = (
        duration_s * z_scan_hz if (duration_s is not None and z_scan_hz is not None) else None
    )
    if expected_frames is not None and expected_frames > 0:
        err0 = abs(d0 - expected_frames) / expected_frames
        err1 = abs(d1 - expected_frames) / expected_frames
        if err0 < err1:
            return {
                "orientation": "time_by_roi",
                "n_frames": d0,
                "n_rois": d1,
                "expected_frames_from_clock": round(expected_frames, 2),
                "clock_rel_err": round(err0, 4),
            }
        return {
            "orientation": "roi_by_time",
            "n_rois": d0,
            "n_frames": d1,
            "expected_frames_from_clock": round(expected_frames, 2),
            "clock_rel_err": round(err1, 4),
        }
    # Heuristic fallback: ROIs >> frames in light-sheet zebrafish.
    if d0 >= d1:
        return {
            "orientation": "roi_by_time",
            "n_rois": d0,
            "n_frames": d1,
            "expected_frames_from_clock": None,
            "clock_rel_err": None,
        }
    return {
        "orientation": "time_by_roi",
        "n_frames": d0,
        "n_rois": d1,
        "expected_frames_from_clock": None,
        "clock_rel_err": None,
    }


def audit_trace_h5(trace_path: Path, metadata_summary: dict[str, Any]) -> dict[str, Any]:
    """Read-only HDF5 tree inventory and Gate 1/2 fluorescence integrity audit."""
    datasets: list[dict[str, Any]] = []
    with h5py.File(trace_path, "r") as f:
        root_attrs = _safe_attrs(f.attrs)

        def _visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                try:
                    filters = dict(obj._filters) if getattr(obj, "_filters", None) else {}
                except Exception:
                    filters = {}
                datasets.append(
                    {
                        "path": f"/{name}",
                        "shape": [int(x) for x in obj.shape],
                        "ndim": int(obj.ndim),
                        "dtype": str(obj.dtype),
                        "dtype_kind": str(obj.dtype.kind),
                        "chunks": list(obj.chunks) if obj.chunks is not None else None,
                        "compression": obj.compression,
                        "filters": filters,
                        "attrs": _safe_attrs(obj.attrs),
                    }
                )

        f.visititems(_visit)
        ds_path = _choose_trace_dataset(datasets)
        ds = f[ds_path]
        orient = _infer_orientation(
            (int(ds.shape[0]), int(ds.shape[1])),
            metadata_summary.get("duration_s"),
            metadata_summary.get("z_scan_hz"),
        )
        n_rois = int(orient["n_rois"])
        n_frames = int(orient["n_frames"])

        # Stream in ROI chunks (or read full array if time_by_roi and moderate size).
        chunk_rois = 2048
        non_finite = 0
        zero_rows = 0
        constant_rows = 0
        unique_hashes: set[bytes] = set()
        val_min = float("inf")
        val_max = float("-inf")

        if orient["orientation"] == "roi_by_time":
            sample_blocks: list[np.ndarray] = []
            for start in range(0, n_rois, chunk_rois):
                end = min(n_rois, start + chunk_rois)
                block = np.asarray(ds[start:end, :], dtype=np.float32)
                finite_mask = np.isfinite(block)
                non_finite += int(block.size - np.count_nonzero(finite_mask))
                row_finite = np.all(finite_mask, axis=1)
                if np.any(finite_mask):
                    fvals = block[finite_mask]
                    val_min = min(val_min, float(np.min(fvals)))
                    val_max = max(val_max, float(np.max(fvals)))
                    # Subsample at most ~200k floats per block for memory-safe quantile estimation.
                    stride = max(1, fvals.size // 200_000)
                    sample_blocks.append(fvals[::stride])
                row_ptp = np.ptp(np.where(finite_mask, block, 0.0), axis=1)
                row_zero = np.all(block == 0.0, axis=1)
                zero_rows += int(np.count_nonzero(row_zero))
                constant_rows += int(np.count_nonzero(row_finite & (~row_zero) & (row_ptp == 0.0)))
                valid_idx = np.flatnonzero(row_finite & (row_ptp > 0.0))
                for idx in valid_idx:
                    unique_hashes.add(
                        hashlib.blake2b(block[idx].tobytes(), digest_size=16).digest()
                    )
            quant_sample = np.concatenate(sample_blocks) if sample_blocks else np.array([], dtype=np.float32)
        else:
            # time_by_roi: transpose full array if <= ~1.5 GB float32, else chunk over columns
            raw = np.asarray(ds[:, :], dtype=np.float32).T
            finite_mask = np.isfinite(raw)
            non_finite = int(raw.size - np.count_nonzero(finite_mask))
            fvals = raw[finite_mask]
            if fvals.size:
                val_min = float(np.min(fvals))
                val_max = float(np.max(fvals))
            stride = max(1, fvals.size // 2_000_000)
            quant_sample = fvals[::stride] if fvals.size else np.array([], dtype=np.float32)
            row_finite = np.all(finite_mask, axis=1)
            row_ptp = np.ptp(np.where(finite_mask, raw, 0.0), axis=1)
            row_zero = np.all(raw == 0.0, axis=1)
            zero_rows = int(np.count_nonzero(row_zero))
            constant_rows = int(np.count_nonzero(row_finite & (~row_zero) & (row_ptp == 0.0)))
            for idx in np.flatnonzero(row_finite & (row_ptp > 0.0)):
                unique_hashes.add(hashlib.blake2b(raw[idx].tobytes(), digest_size=16).digest())

        if quant_sample.size:
            p01, med, p99 = [float(x) for x in np.percentile(quant_sample, [1.0, 50.0, 99.0])]
        else:
            p01 = med = p99 = float("nan")

    unique_valid_rois = len(unique_hashes)
    return {
        "root_attrs": root_attrs,
        "datasets": datasets,
        "selected_dataset": ds_path,
        **orient,
        "non_finite_count": non_finite,
        "zero_rows": zero_rows,
        "constant_rows": constant_rows,
        "unique_valid_roi_count": unique_valid_rois,
        "gate1_min_4608_rois_pass": unique_valid_rois >= GATE1_MIN_ROIS,
        "value_stats": {
            "min": val_min if np.isfinite(val_min) else None,
            "p01": p01 if np.isfinite(p01) else None,
            "median": med if np.isfinite(med) else None,
            "p99": p99 if np.isfinite(p99) else None,
            "max": val_max if np.isfinite(val_max) else None,
        },
    }


def run_intake(out_dir: Path, metadata_only: bool = False, audit_only: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    if audit_only:
        manifest_path = out_dir / "blind6_intake.json"
        if not manifest_path.exists():
            # Allow reconstructing specs directly from BLIND6_SPECS when local files already exist.
            specs = [dict(s) for s in BLIND6_SPECS]
        else:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            specs = prev["fish"]
        for spec in specs:
            fdir = out_dir / spec["fish_key"]
            meta_path = fdir / "metadata.json"
            trace_path = fdir / "traces.h5"
            if not meta_path.exists() or not trace_path.exists():
                raise FileNotFoundError(
                    f"Missing cached file for {spec['fish_key']} in {fdir}"
                )
            trace_fp = _file_fingerprint(trace_path)
            if (
                trace_fp["bytes"] != spec["expected_bytes"]
                or trace_fp["crc32"] != spec["expected_crc32"]
            ):
                raise RuntimeError(
                    f"Cached trace CRC/size mismatch for {spec['fish_key']}: {trace_fp}"
                )
            meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_summary = parse_stytra_metadata(meta_raw)
            hdf5_audit = audit_trace_h5(trace_path, meta_summary)
            records.append(
                {
                    **{k: spec[k] for k in ("fish_key", "trial_type", "modality", "trace_member", "expected_bytes", "expected_crc32")},
                    "metadata_member": spec.get("metadata_member"),
                    "metadata_path": str(meta_path),
                    "trace_path": str(trace_path),
                    "trace_fingerprint": trace_fp,
                    "metadata": meta_summary,
                    "hdf5_audit": hdf5_audit,
                }
            )
    else:
        ranges_path = out_dir / "blind6_zip_ranges.json"
        resolved: list[dict[str, Any]] | None = None
        if ranges_path.exists() and not metadata_only:
            try:
                cached_ranges = json.loads(ranges_path.read_text(encoding="utf-8"))
                entries = cached_ranges.get("entries", [])
                if (
                    len(entries) == len(BLIND6_SPECS)
                    and [e.get("fish_key") for e in entries] == [s["fish_key"] for s in BLIND6_SPECS]
                    and all("trace_range" in e and "metadata_member" in e for e in entries)
                ):
                    resolved = entries
            except Exception:
                resolved = None

        if resolved is None:
            fh, zf = _open_remote_zip()
            try:
                resolved = _discover_zip_entries(fh, zf)
            finally:
                zf.close()
                fh.close()
            ranges_path.write_text(
                json.dumps(
                    {
                        "doi": DOI,
                        "archive": ARCHIVE,
                        "archive_size": ARCHIVE_SIZE,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "entries": resolved,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # Verify or fetch the 6 small metadata JSON files cleanly.
        meta_results: dict[str, dict[str, Any]] = {}
        for spec in resolved:
            fdir = out_dir / spec["fish_key"]
            meta_path = fdir / "metadata.json"
            fp = _download_member(
                spec["metadata_member"],
                meta_path,
                spec["metadata_bytes"],
                spec["metadata_crc32"],
            )
            meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_results[spec["fish_key"]] = {
                "path": str(meta_path),
                "fingerprint": fp,
                "summary": parse_stytra_metadata(meta_raw),
            }

        if metadata_only:
            preflight_records = []
            for spec in resolved:
                m = meta_results[spec["fish_key"]]
                preflight_records.append(
                    {
                        "fish_key": spec["fish_key"],
                        "trial_type": spec["trial_type"],
                        "modality": spec["modality"],
                        "trace_member": spec["trace_member"],
                        "expected_bytes": spec["expected_bytes"],
                        "expected_crc32": spec["expected_crc32"],
                        "metadata_member": spec["metadata_member"],
                        "metadata_path": m["path"],
                        "metadata_fingerprint": m["fingerprint"],
                        "metadata": m["summary"],
                    }
                )
            fish_ids = [r["metadata"]["fish_id"] for r in preflight_records]
            sessions = [
                (r["metadata"]["fish_id"], r["metadata"]["session_id"]) for r in preflight_records
            ]
            identities = [
                (r["metadata"]["acquisition_date"], r["metadata"]["fish_id"], r["metadata"]["session_id"])
                for r in preflight_records
            ]
            payload = {
                "doi": DOI,
                "archive": ARCHIVE,
                "mode": "metadata_only",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "total_trace_bytes": sum(r["expected_bytes"] for r in preflight_records),
                "distinct_fish_ids": len(set(fish_ids)),
                "distinct_fish_identities": len(set(identities)),
                "distinct_fish_session_pairs": len(set(sessions)),
                "any_dev_fish_overlap": any(r["metadata"]["is_dev_fish_overlap"] for r in preflight_records),
                "fish": preflight_records,
            }
            (out_dir / "blind6_metadata_preflight.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            return payload

        # Full intake: download missing traces via byte-resumable HTTP Range requests (max_workers=2).
        trace_fps: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_to_key = {
                pool.submit(
                    _download_zip_payload,
                    spec["fish_key"],
                    spec["trace_range"],
                    out_dir / spec["fish_key"] / "traces.h5",
                ): spec["fish_key"]
                for spec in resolved
            }
            for fut in as_completed(fut_to_key):
                fkey = fut_to_key[fut]
                trace_fps[fkey] = fut.result()

        for spec in resolved:
            fkey = spec["fish_key"]
            trace_path = out_dir / fkey / "traces.h5"
            m = meta_results[fkey]
            hdf5_audit = audit_trace_h5(trace_path, m["summary"])
            records.append(
                {
                    "fish_key": fkey,
                    "trial_type": spec["trial_type"],
                    "modality": spec["modality"],
                    "trace_member": spec["trace_member"],
                    "expected_bytes": spec["expected_bytes"],
                    "expected_crc32": spec["expected_crc32"],
                    "metadata_member": spec["metadata_member"],
                    "metadata_path": m["path"],
                    "trace_path": str(trace_path),
                    "trace_fingerprint": trace_fps[fkey],
                    "metadata": m["summary"],
                    "hdf5_audit": hdf5_audit,
                }
            )

    fish_ids = [r["metadata"]["fish_id"] for r in records]
    sessions = [(r["metadata"]["fish_id"], r["metadata"]["session_id"]) for r in records]
    identities = [
        (r["metadata"]["acquisition_date"], r["metadata"]["fish_id"], r["metadata"]["session_id"])
        for r in records
    ]
    summary = {
        "doi": DOI,
        "archive": ARCHIVE,
        "mode": "audit_only" if audit_only else "full_intake",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "n_fish": len(records),
        "distinct_fish_ids": len(set(fish_ids)),
        "distinct_fish_identities": len(set(identities)),
        "distinct_fish_session_pairs": len(set(sessions)),
        "any_dev_fish_overlap": any(r["metadata"]["is_dev_fish_overlap"] for r in records),
        "all_gate1_4608_rois_pass": all(r["hdf5_audit"]["gate1_min_4608_rois_pass"] for r in records),
        "any_non_finite": any(r["hdf5_audit"]["non_finite_count"] > 0 for r in records),
        "fish": records,
    }
    (out_dir / "blind6_intake.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    result = run_intake(args.out, metadata_only=args.metadata_only, audit_only=args.audit_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
