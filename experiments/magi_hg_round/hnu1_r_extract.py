"""Phase 2.2 HNU1-R resumable low-disk streaming Schaefer-100 causal extractor."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request

import nibabel as nib
import numpy as np

from . import hnu1_admission_probe as h1a

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "results/magi_hg/hnu1_r_v1_protocol.json"
MANIFEST_PATH = ROOT / "results/magi_hg/hnu1_r_v1_manifest.json"
DEFAULT_CACHE_DIR = Path.home() / "Library/Caches/magi-hg/hnu1-r-schaefer100-v1"
PROTOCOL_SHA256 = "ff0aad87103e4b3c34aa9162861569270fd1ffb2613c695fa12783fb139bc9af"


class _RangeUnsupportedError(RuntimeError):
    """Raised when server ignores Range header and returns HTTP 200."""


def _byte_ranges(total_bytes: int, n_chunks: int) -> list[tuple[int, int]]:
    """Split [0, total_bytes - 1] into n_chunks contiguous inclusive (start, end) byte ranges."""
    if total_bytes <= 0 or n_chunks <= 0:
        raise ValueError(f"total_bytes and n_chunks must be positive: got {total_bytes}, {n_chunks}")
    k = min(int(n_chunks), int(total_bytes))
    base, rem = divmod(int(total_bytes), k)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for idx in range(k):
        size = base + (1 if idx < rem else 0)
        ranges.append((pos, pos + size - 1))
        pos += size
    return ranges


def _download_single_with_retry(
    url: str,
    dst: Path,
    expected_bytes: int | None = None,
    max_retries: int = 5,
    timeout_s: int = 60,
) -> dict:
    """Stream URL to dst in 256 KiB blocks with length checks, streaming SHA-256, and retries."""
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url)
            hasher = sha256()
            written = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, dst.open("wb") as out_f:
                cl_hdr = resp.headers.get("Content-Length")
                cl_expected = int(cl_hdr) if cl_hdr is not None else None
                while True:
                    blk = resp.read(262144)
                    if not blk:
                        break
                    out_f.write(blk)
                    hasher.update(blk)
                    written += len(blk)
            if cl_expected is not None and written != cl_expected:
                raise RuntimeError(f"Content-Length mismatch for {url}: {written} != {cl_expected}")
            if expected_bytes is not None and written != int(expected_bytes):
                raise RuntimeError(f"Expected byte size mismatch for {url}: {written} != {expected_bytes}")
            return {"url": url, "bytes": written, "sha256": hasher.hexdigest()}
        except (OSError, urllib.error.URLError, http.client.HTTPException, RuntimeError) as exc:
            last_err = exc
            if dst.exists():
                dst.unlink()
            if attempt < max_retries:
                time.sleep(min(2.0**attempt, 20.0))
    assert last_err is not None
    raise last_err


def _download_range_chunk(
    url: str,
    start: int,
    end: int,
    part_path: Path,
    max_retries: int = 5,
    timeout_s: int = 60,
) -> int:
    """Download inclusive HTTP byte range [start, end] to part_path with exponential-backoff retries."""
    expected_len = end - start + 1
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            written = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status == 200:
                    raise _RangeUnsupportedError(f"Server returned 200 instead of 206 for {url}")
                if status != 206:
                    raise RuntimeError(f"Unexpected HTTP status {status} for range {start}-{end} of {url}")
                with part_path.open("wb") as out_f:
                    while True:
                        blk = resp.read(262144)
                        if not blk:
                            break
                        out_f.write(blk)
                        written += len(blk)
            if written != expected_len:
                raise RuntimeError(f"Range chunk mismatch ({start}-{end}): {written} != {expected_len}")
            return written
        except _RangeUnsupportedError:
            if part_path.exists():
                part_path.unlink()
            raise
        except (OSError, urllib.error.URLError, http.client.HTTPException, RuntimeError) as exc:
            last_err = exc
            if part_path.exists():
                part_path.unlink()
            if attempt < max_retries:
                time.sleep(min(2.0**attempt, 20.0))
    assert last_err is not None
    raise last_err


def _download_resilient_with_receipt(
    url: str,
    dst: Path,
    expected_bytes: int | None = None,
    range_chunks: int = 4,
    max_retries: int = 5,
) -> dict:
    """Download file via parallel HTTP Range chunks (for large known-size payloads) with single-stream retry fallback."""
    if expected_bytes is None or int(expected_bytes) < 16 * 1024 * 1024 or int(range_chunks) <= 1:
        return _download_single_with_retry(url, dst, expected_bytes=expected_bytes, max_retries=max_retries)

    exp_total = int(expected_bytes)
    ranges = _byte_ranges(exp_total, int(range_chunks))
    part_paths = [dst.with_name(f"{dst.name}.part{i}") for i in range(len(ranges))]
    fallback_single = False
    try:
        try:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                futs = [
                    pool.submit(_download_range_chunk, url, st, en, pp, max_retries)
                    for (st, en), pp in zip(ranges, part_paths)
                ]
                for fut in futs:
                    fut.result()
            hasher = sha256()
            total_written = 0
            with dst.open("wb") as out_f:
                for pp in part_paths:
                    with pp.open("rb") as in_f:
                        while True:
                            blk = in_f.read(1048576)
                            if not blk:
                                break
                            out_f.write(blk)
                            hasher.update(blk)
                            total_written += len(blk)
            if total_written != exp_total:
                dst.unlink(missing_ok=True)
                raise RuntimeError(f"Merged byte count mismatch for {url}: {total_written} != {exp_total}")
            return {"url": url, "bytes": total_written, "sha256": hasher.hexdigest()}
        except _RangeUnsupportedError:
            fallback_single = True
    finally:
        for pp in part_paths:
            if pp.exists():
                pp.unlink()

    if fallback_single:
        return _download_single_with_retry(url, dst, expected_bytes=exp_total, max_retries=max_retries)
    raise RuntimeError(f"Unreachable state downloading {url}")


def extract_all_subjects(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    group: str = "all",
    max_subjects: int | None = None,
) -> dict:
    """Stream subjects one by one through /tmp, save compact .npz + metadata, and unlink all images."""
    raw_proto = PROTOCOL_PATH.read_bytes()
    if sha256(raw_proto).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("HNU1-R protocol SHA-256 mismatch")
    protocol = json.loads(raw_proto.decode("utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    exp_man_sha = protocol["parents"]["hnu1_r_manifest"]["sha256"]
    if sha256(MANIFEST_PATH.read_bytes()).hexdigest() != exp_man_sha:
        raise ValueError("HNU1-R manifest SHA-256 mismatch")

    unseen = list(protocol["cohort"]["unseen_primary_subjects"])
    dev = list(protocol["cohort"]["dev_subjects_excluded_from_primary"])
    if group == "unseen":
        targets = unseen
    elif group == "dev":
        targets = dev
    elif group == "all":
        targets = unseen + dev
    else:
        raise ValueError(f"Unknown group: {group}")
    if max_subjects is not None:
        targets = targets[: int(max_subjects)]

    cache_dir.mkdir(parents=True, exist_ok=True)
    sessions_ordered = list(manifest["expected_sessions"])
    host = str(manifest["host"])
    tmp_dir = Path("/tmp")
    atlas_tmp = tmp_dir / f"hnu1_r_atlas_{os.getpid()}.nii.gz"

    extracted_count = 0
    skipped_cached = 0
    try:
        atlas_downloaded = False
        atlas_data = None
        atlas_affine = None
        atlas_receipt = None

        for idx_s, sub in enumerate(targets, start=1):
            npz_path = cache_dir / f"{sub}.npz"
            meta_path = cache_dir / f"{sub}_meta.json"
            if npz_path.exists() and meta_path.exists():
                try:
                    meta_chk = json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta_chk.get("complete") and len(meta_chk.get("sessions", {})) == len(sessions_ordered):
                        skipped_cached += 1
                        print(f"[HNU1-R Extract] ({idx_s}/{len(targets)}) {sub}: cached skip", flush=True)
                        continue
                except Exception:
                    pass

            free_bytes = shutil.disk_usage(cache_dir).free
            if free_bytes < int(1.5 * 1024**3):
                raise RuntimeError(f"Low free disk ({free_bytes / 1024**3:.2f} GiB < 1.50 GiB) before {sub}")

            if not atlas_downloaded:
                atlas_receipt = _download_resilient_with_receipt(
                    h1a.ATLAS_URL, atlas_tmp, expected_bytes=None, range_chunks=1
                )
                atlas_img = nib.load(atlas_tmp)
                atlas_data = atlas_img.get_fdata()
                atlas_affine = atlas_img.affine.copy()
                del atlas_img
                atlas_downloaded = True

            t_sub = time.perf_counter()
            sub_info = manifest["subjects"][sub]
            xfm_tmp = tmp_dir / f"hnu1_r_{sub}_xfm_{os.getpid()}.h5"
            t1_tmp = tmp_dir / f"hnu1_r_{sub}_t1mask_{os.getpid()}.nii.gz"
            sub_receipts: list[dict] = []
            ts_dict: dict[str, np.ndarray] = {}
            ses_meta: dict[str, dict] = {}

            try:
                xfm_url = f"{host}/{sub_info['xfm_h5']['key']}"
                t1_url = f"{host}/{sub_info['t1_mask']['key']}"
                xfm_bytes = int(sub_info["xfm_h5"]["size"])
                t1_bytes = int(sub_info["t1_mask"]["size"])

                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_xfm = pool.submit(_download_resilient_with_receipt, xfm_url, xfm_tmp, xfm_bytes, 8)
                    fut_t1 = pool.submit(_download_resilient_with_receipt, t1_url, t1_tmp, t1_bytes, 1)
                    sub_receipts.append({"role": "xfm_h5", **fut_xfm.result()})
                    sub_receipts.append({"role": "t1_mask", **fut_t1.result()})

                xfms = h1a.load_itk_h5_composite(xfm_tmp)
                t1_img = nib.load(t1_tmp)
                t1_data = t1_img.get_fdata()
                t1_affine = t1_img.affine.copy()
                del t1_img
                for p_rm in (xfm_tmp, t1_tmp):
                    if p_rm.exists():
                        p_rm.unlink()

                def _extract_session_file(ses: str, bold_tmp: Path, mriqc_tmp: Path) -> None:
                    try:
                        mriqc = json.loads(mriqc_tmp.read_text(encoding="utf-8"))
                        bold_img = nib.load(bold_tmp)
                        bold_4d = bold_img.get_fdata()
                        epi_affine = bold_img.affine.copy()
                        del bold_img

                        rig, dice_b, dice_a = h1a.fit_causal_rigid_epi_to_t1_mask(
                            bold_4d[..., 0], epi_affine, t1_data, t1_affine
                        )
                        ts_ses, cov_stats = h1a.extract_schaefer_native_causal(
                            bold_4d, epi_affine, rig, xfms, atlas_data, atlas_affine
                        )
                        qc_causal = h1a.causal_qc_metrics(bold_4d, ts_ses)
                        ts_dict[ses] = np.asarray(ts_ses, dtype=np.float32)
                        ses_meta[ses] = {
                            "shape": list(bold_4d.shape),
                            "epi0_dice_before": float(dice_b),
                            "epi0_dice_after": float(dice_a),
                            "covered_parcels_ge5vox": int(cov_stats["covered_parcels_ge5vox"]),
                            "fd_mean": float(mriqc["fd_mean"]),
                            "tsnr_mriqc": float(mriqc["tsnr"]),
                            "dummy_trs": int(mriqc["dummy_trs"]),
                            "causal_tsnr_median": float(qc_causal["causal_tsnr_median_post_t0"]),
                        }
                        del bold_4d, ts_ses
                    finally:
                        for p_rm in (bold_tmp, mriqc_tmp):
                            if p_rm.exists():
                                p_rm.unlink()
                    gc.collect()

                def _download_session_pair(ses: str, b_tmp: Path, q_tmp: Path) -> tuple[dict, dict]:
                    s_entry = sub_info["sessions"][ses]
                    r_q = _download_resilient_with_receipt(
                        f"{host}/{s_entry['mriqc_key']}", q_tmp, int(s_entry["mriqc_size"]), 1
                    )
                    r_b = _download_resilient_with_receipt(
                        f"{host}/{s_entry['bold_key']}", b_tmp, int(s_entry["bold_size"]), 4
                    )
                    return r_b, r_q

                # Download sessions in pairs (2 sessions x 4 HTTP range sockets = 8 sockets), extract sequentially
                for b_start in range(0, len(sessions_ordered), 2):
                    batch = sessions_ordered[b_start : b_start + 2]
                    batch_paths: dict[str, tuple[Path, Path]] = {}
                    try:
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            fut_batch = {}
                            for ses in batch:
                                b_tmp = tmp_dir / f"hnu1_r_{sub}_{ses}_bold_{os.getpid()}.nii.gz"
                                q_tmp = tmp_dir / f"hnu1_r_{sub}_{ses}_mriqc_{os.getpid()}.json"
                                batch_paths[ses] = (b_tmp, q_tmp)
                                fut_batch[ses] = pool.submit(_download_session_pair, ses, b_tmp, q_tmp)
                            for ses in batch:
                                r_b, r_q = fut_batch[ses].result()
                                sub_receipts.append({"role": f"{ses}_bold", **r_b})
                                sub_receipts.append({"role": f"{ses}_mriqc", **r_q})
                        for ses in batch:
                            b_tmp, q_tmp = batch_paths[ses]
                            _extract_session_file(ses, b_tmp, q_tmp)
                    finally:
                        for ses in batch:
                            for p_rm in batch_paths.get(ses, ()):
                                if p_rm.exists():
                                    p_rm.unlink()

                # Atomic write .npz then _meta.json
                tmp_npz = cache_dir / f".tmp_{sub}.npz"
                np.savez_compressed(tmp_npz, **ts_dict)
                tmp_npz.replace(npz_path)

                meta_obj = {
                    "subject": sub,
                    "is_dev": bool(sub_info["is_dev"]),
                    "complete": True,
                    "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": float(time.perf_counter() - t_sub),
                    "npz_sha256": sha256(npz_path.read_bytes()).hexdigest(),
                    "atlas_receipt": atlas_receipt,
                    "total_streamed_bytes": int(sum(r["bytes"] for r in sub_receipts)),
                    "sessions": ses_meta,
                }
                tmp_meta = cache_dir / f".tmp_{sub}_meta.json"
                tmp_meta.write_text(json.dumps(meta_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                tmp_meta.replace(meta_path)

                min_cov = min(v["covered_parcels_ge5vox"] for v in ses_meta.values())
                mean_fd = float(np.mean([v["fd_mean"] for v in ses_meta.values()]))
                extracted_count += 1
                print(
                    f"[HNU1-R Extract] ({idx_s}/{len(targets)}) {sub}: 10/10 ses in {meta_obj['elapsed_s']:.1f}s, "
                    f"min_cov={min_cov}/100, mean_fd={mean_fd:.4f}, npz_KB={npz_path.stat().st_size // 1024}",
                    flush=True,
                )
            finally:
                for p_rm in (xfm_tmp, t1_tmp):
                    if p_rm.exists():
                        p_rm.unlink()
                gc.collect()
    finally:
        if atlas_tmp.exists():
            atlas_tmp.unlink()

    return {
        "targets": len(targets),
        "extracted_now": extracted_count,
        "skipped_cached": skipped_cached,
        "cache_dir": str(cache_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--group", choices=("all", "unseen", "dev"), default="all")
    parser.add_argument("--max-subjects", type=int, default=None)
    args = parser.parse_args()
    summary = extract_all_subjects(cache_dir=args.cache_dir, group=args.group, max_subjects=args.max_subjects)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
