"""Audit the first 28 frozen M0-Stim pairs; never materialize the embargo or test arrays."""
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from math import prod
import os
from pathlib import Path
import platform
from stat import S_ISREG
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from numpy.lib import format as npy

from . import launch_contract as contract, m0_stim_train_stats as stats

PROTOCOL = {"path": "results/magi_hg/m0_stim_train_diagnostics_v1_protocol.json",
            "sha256": "39bb1f559cd77e39ef9fcad843d758a9633f5b36161b4b5fd1cbbfde9c0316f1",
            "commit": "e259647f9ae57ab7c011e4011b2cea6d1d0b9358"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def hash_file(path):
    with path.open("rb") as reader:
        return file_digest(reader, "sha256").hexdigest()


def parent_check(cfg):
    s, se = cfg["source"], cfg["selection"]
    original = contract.pinned_json(s["parent_protocol"])
    for path, h in s["extractor_code_sha256"].items():
        require(hash_file(contract.ROOT / path) == h, "A pinned original extractor changed")
    old = original["selection"]
    f, g, total = old["n_fit"], old["n_embargo"], old["n_pulses"]
    require(original["source"]["asset_id"] == s["asset_id"] and original["source"]["version"] == s["release"]
            and original["source"]["dandiset"] == s["dandiset"] and original["local_excerpt"] == s["file"]
            and [f, g, total] == [28, 4, 48] and se["n_archive_pairs"] == total
            and [se[k] for k in ("training_pairs_half_open", "embargo_pairs_half_open", "test_pairs_half_open")]
            == [[0, f], [f, f+g], [f+g, total]]
            and all(se[a] == old[b] for a, b in (("baseline_window_ms_half_open", "baseline_ms"),
                ("response_window_ms_half_open", "post_ms"), ("bin_ms", "bin_ms"), ("pseudo_shift_s", "pseudo_shift_s"),
                ("n_eeg", "eeg_channels"), ("regions", "unit_locations"), ("units_per_region", "units_per_region"))),
            "Training diagnostics differ from the archived acquisition")


def train_member(archive, member, shape, n):
    dtype = np.dtype("<f8")
    require(shape[0] == 2 and 0 < n < shape[1], "A training prefix must leave the archived tail unread")
    with archive.open(member) as f:
        require(npy.read_magic(f) == (1, 0), "Unexpected NPY format in the frozen excerpt")
        found, fortran, typ = npy.read_array_header_1_0(f, max_header_size=1024)
        require(found == shape and not fortran and typ.str == dtype.str, "Unexpected shape, order or dtype in locked excerpt")
        base = f.tell()
        row_bytes = prod(shape[2:]) * dtype.itemsize
        expected_end = base + prod(shape) * dtype.itemsize
        require(archive.getinfo(member).file_size == expected_end, "Unexpected uncompressed length")
        values = np.empty((2, n, *shape[2:]), dtype=dtype)
        read = []
        for stream in range(2):
            begin = base + stream * shape[1] * row_bytes
            count = n * row_bytes
            target = memoryview(values[stream]).cast("B")
            require(f.seek(begin) == begin and f.readinto(target) == count and f.tell() == begin + count,
                    "Cannot read the exact training numeric range")
            read.append({"stream": "true" if stream == 0 else "shifted", "rows_half_open": [0, n],
                         "member_uncompressed_bytes_half_open": [begin, begin + count], "sha256": sha256(target).hexdigest()})
    return values, {"member": member, "verified_full_shape_from_header": list(shape), "decoded_training_shape": list(values.shape),
                    "decoded_numeric_bytes": values.nbytes, "training_extents": read}


def read_training_excerpt(path, cfg):
    s, se = cfg["source"], cfg["selection"]
    n = se["training_pairs_half_open"][1]
    total, chans = se["n_archive_pairs"], se["n_eeg"] + len(se["regions"])
    pre0, pre1 = se["baseline_window_ms_half_open"]
    post0, post1 = se["response_window_ms_half_open"]
    w = se["bin_ms"]
    shapes = {"pre.npy": (2, total, (pre1 - pre0) // w, chans), "post.npy": (2, total, (post1 - post0) // w, chans),
              "centers_s.npy": (2, total)}
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as reader:
        meta = os.fstat(reader.fileno())
        require(S_ISREG(meta.st_mode) and meta.st_size == s["bytes"], "Local frozen excerpt file/size changed")
        require(file_digest(reader, "sha256").hexdigest() == s["sha256"], "Local frozen excerpt SHA-256 changed")
        reader.seek(0)
        with ZipFile(reader) as archive:
            entries = archive.infolist()
            require(len(entries) == 4 and {x.filename for x in entries} == {*shapes, "audit.npy"}
                    and all(x.compress_type in (ZIP_DEFLATED, ZIP_STORED) and not x.flag_bits & 1 for x in entries)
                    and sum(x.file_size for x in entries) <= 1024 * 1024, "Unexpected NPZ member roster or size")
            decoded = [train_member(archive, k, shape, n) for k, shape in shapes.items()]
    (pre, p), (post, q), (centers, c) = decoded
    require(all(np.isfinite(a).all() for a in (pre, post, centers)) and np.all(np.diff(centers[0]) > 0)
            and np.array_equal(centers[1], centers[0] + se["pseudo_shift_s"]), "Invalid training-only values or pair time axes")
    spacing = np.diff(np.sort(centers, axis=None))
    require(np.all(spacing >= (post1-pre0)/1000. - 1e-10), "Training true/shifted observation windows overlap")
    spike_scale = se["units_per_region"] * w / 1000.
    for y in (pre, post):
        counts = y[..., se["n_eeg"]:] * spike_scale
        require(np.all(counts >= 0.) and np.allclose(counts, np.rint(counts), atol=1e-8, rtol=0.),
                "Regional training rates do not reconcile to archived native counts")
    return pre, post, {"source_sha256": s["sha256"], "source_bytes": meta.st_size, "numerically_decoded_members": [p, q, c],
                       "decoded_training_numeric_bytes": p["decoded_numeric_bytes"] + q["decoded_numeric_bytes"] + c["decoded_numeric_bytes"],
                       "decoded_embargo_rows": 0, "decoded_test_rows": 0, "network_requests": 0,
                       "n_paired_training_trials": n, "training_true_span_s": float(centers[0,-1] - centers[0,0]),
                       "min_center_spacing_s": float(spacing.min()), "pair_offsets_exact": True, "count_consistent": True}


def main():
    cfg = contract.pinned_json(PROTOCOL)
    out = contract.ROOT / cfg["artifacts"]["result"]
    require(not out.exists() and not out.is_symlink(), "Cannot overwrite the frozen M0-Stim training result")
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    require(all(v == cfg["runtime"][k] for k, v in runtime.items()), "The diagnostic runtime differs from the lock")
    parent_check(cfg)
    src = cfg["source"]
    path = Path.home() / "Library/Caches/magi-hg" / src["cache_dir_name"] / src["file"]
    started = datetime.now(timezone.utc).isoformat()
    pre, post, read = read_training_excerpt(path, cfg)
    measured = stats.evaluate(pre, post, cfg)
    report = {"schema": "magi_hg.m0_stim.training_diagnostics.results.v1", "protocol": PROTOCOL, "source": src,
              "started_at_utc": started, "runtime": runtime, "training_only_read_audit": read, "readouts": measured,
              "runner_sha256": {str(p.relative_to(contract.ROOT)): hash_file(p) for p in
                                 (Path(__file__).resolve(), Path(stats.__file__).resolve())},
              "policy": {"historical_score_or_baseline_changed": False, "empirical_intervention_unlocked": False,
                         "automatic_promotion": "none"}}
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"[M0-Stim training] {out.name} ({read['n_paired_training_trials']} pairs)", flush=True)
    for key, val in measured.items():
        print(f"[M0-Stim training] {key}: prestate={val['prestate_consistency']['status']} "
              f"response_shape={val['response_repeatability']['status']}", flush=True)


if __name__ == "__main__":
    main()
