"""Wave-4 Z-P0-D1 decision-complexity scaling runner.

Semi-synthetic closed-loop validation of the excess-risk scaling law
O(sigma * sqrt(log|S| / n_eff)) on frozen per-fish linear-Gaussian generative
models. TRUE risk J(S) is deterministic (Riccati covariance propagation);
validation estimates use vectorized noise-replicate simulation with shared
precomputed gains. Protocol must be frozen (SHA pinned below) before any
execution mode other than selftest/dry structural checks.

CLI:
    python -m experiments.magi_hg_round.z_p0_d1_scaling selftest
    python -m experiments.magi_hg_round.z_p0_d1_scaling pilot --fish N [--members M]
    python -m experiments.magi_hg_round.z_p0_d1_scaling run --workers N
"""
from __future__ import annotations

import os

# Single-threaded BLAS per worker avoids oversubscription across process pools
# and is faster for the small batched GEMMs used by the D1 execution driver.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from . import z_p0_d1_scaling_exec as dexec

PROTOCOL_SHA256 = "e50b0db753cd8ab28bbc0a8a1fdee782241baaddc4028c3e7276d450af8a2a35"
PROTOCOL_PATH = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_protocol.json"
RESULTS_PATH = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_results.json"
STORE_DIR = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"

SCHEMA = "magi_hg.z_p0_d1_scaling.results.v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
WINDOWS_N = (20, 30, 60, 120, 180, 420)
BANK_SIZES = (1, 16, 256, 1024, 4096)
BANK_MAX = 4096
N_REP = 100
SUBSET_K = 24
N_CHANNELS = 38
SEED_BANK_BASE = 20261501
SEED_SIM_BASE = 20261502


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_protocol_frozen() -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(f"protocol not frozen: {PROTOCOL_PATH}")
    actual = _sha_file(PROTOCOL_PATH)
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__":
        raise RuntimeError("runner PROTOCOL_SHA256 still pending — run scripts/magi_hg_z_d1_freeze_protocol.py --write")
    if actual != PROTOCOL_SHA256:
        raise RuntimeError(f"protocol SHA mismatch: file {actual} vs pinned {PROTOCOL_SHA256}")
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def _verify_pinned_inputs(protocol: dict) -> None:
    """Verify every hashed parent artifact named by the frozen protocol."""
    for key, entry in protocol.get("parents", {}).items():
        if not isinstance(entry, dict):
            continue
        rel_path = entry.get("path")
        digest = entry.get("sha256")
        if not rel_path or not digest:
            continue
        path = ROOT / rel_path
        if not path.exists():
            raise FileNotFoundError(f"pinned parent missing ({key}): {rel_path}")
        actual = _sha_file(path)
        if actual != digest:
            raise RuntimeError(f"pinned parent hash mismatch ({key}): {actual} != {digest}")
    pinned = protocol.get("pinned_inputs", {}).get("param_store", {})
    if pinned.get("manifest_sha256"):
        manifest = STORE_DIR / "manifest.json"
        actual = _sha_file(manifest)
        if actual != pinned["manifest_sha256"]:
            raise RuntimeError(f"param store manifest hash mismatch: {actual} != {pinned['manifest_sha256']}")


def _runtime() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "h5py"):
        try:
            packages[name] = version(name)
        except Exception:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
    }


def _eval_fish_worker(payload: tuple[int, str, int, str]) -> dict:
    f_idx, store_dir, members, fish_name = payload
    return dexec.evaluate_fish(int(f_idx), Path(store_dir), members=int(members), fish_name=str(fish_name))


def _atomic_write_json(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically, refusing to overwrite."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Archive already exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp_path, path)
        except FileExistsError:
            raise FileExistsError(f"Archive already exists: {path.name}")
        except OSError:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Archive already exists: {path.name}")
            os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _result_payload(rows: dict, started: str, finished: str,
                    all_finite: bool, selfcheck_all_pass: bool,
                    total_fish: int) -> dict:
    n_fish = len(rows)
    complete = bool(n_fish == int(total_fish))
    return {
        "schema": SCHEMA,
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": PROTOCOL_SHA256,
        "runner_sha256": _sha_file(Path(__file__)),
        "exec_sha256": _sha_file(Path(dexec.__file__)),
        "scored": False,
        "promotion": "none",
        "complete": complete,
        "created_utc": started,
        "finished_utc": finished,
        "runtime": _runtime(),
        "runtime_s": _parse_elapsed(started, finished),
        "n_fish": int(n_fish),
        "analysis": {
            "rows": rows,
            "invariants": {
                "n_fish": int(n_fish),
                "all_finite": bool(all_finite),
                "device_selfcheck_all_pass": bool(selfcheck_all_pass),
                "scored": False,
            },
        },
    }


def _parse_elapsed(started: str, finished: str) -> float:
    try:
        t0 = datetime.fromisoformat(started)
        t1 = datetime.fromisoformat(finished)
        return float((t1 - t0).total_seconds())
    except Exception:
        return float("nan")


def _run_pilot(protocol: dict, args) -> None:
    fish_names = list(protocol["fish"])
    if args.fish is None:
        raise SystemExit("pilot requires --fish N (1-based fish index)")
    fish_n = int(args.fish)
    if fish_n < 1 or fish_n > len(fish_names):
        raise SystemExit(f"--fish must be in [1, {len(fish_names)}], got {fish_n}")
    members = int(args.members) if args.members is not None else BANK_MAX
    f_idx = fish_n - 1
    print(f"[Z-P0-D1] pilot fish{fish_n} members={members}", flush=True)
    t0 = time.perf_counter()
    out = dexec.evaluate_fish(f_idx, STORE_DIR, members=members, fish_name=fish_names[f_idx])
    row = out["row"]
    for skey in SLICES:
        sl = row["slices"][skey]
        sc = sl["device_selfcheck"]
        meta = sl["members_meta"]
        timing = meta.get("timing", {})
        ex = np.asarray(sl["excess"], dtype=np.float64)  # (rep, n_idx, bank_idx)
        med_n20 = [float(v) for v in np.median(ex[:, 0, :], axis=0)]
        med_n420 = [float(v) for v in np.median(ex[:, -1, :], axis=0)]
        nb = ex.shape[2]
        probes = [
            float(ex[0, 0, nb - 1]),
            float(ex[0, -1, nb - 1]),
            float(ex[min(50, ex.shape[0] - 1), 2, min(1, nb - 1)]),
        ]
        print(
            f"[Z-P0-D1] fish{fish_n} {skey} elapsed={timing.get('slice_total_s', 0.0):.2f}s "
            f"precompute={timing.get('precompute_s', 0.0):.2f}s "
            f"members_s={timing.get('members_s', 0.0):.2f}s "
            f"banks={meta['bank_sizes']} selfcheck={json.dumps(sc, sort_keys=True)} "
            f"median_excess_n20={json.dumps(med_n20)} "
            f"median_excess_n420={json.dumps(med_n420)} "
            f"probe_excess={json.dumps(probes)}",
            flush=True,
        )
    total = time.perf_counter() - t0
    print(
        f"[Z-P0-D1] fish{fish_n} total elapsed={total:.2f}s "
        f"selfcheck_pass={out['device_selfcheck_all_pass']}",
        flush=True,
    )
    if not out["all_finite"] or not out["device_selfcheck_all_pass"]:
        raise RuntimeError("pilot invariant failure")


def _run_all(protocol: dict, args) -> None:
    output = RESULTS_PATH
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Archive already exists: {output.name}")
    _verify_pinned_inputs(protocol)
    fish_names = list(protocol["fish"])
    workers = int(getattr(args, "workers", 4) or 1)
    if workers < 1:
        raise SystemExit("--workers must be >= 1")
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    payloads = [(f_idx, str(STORE_DIR), BANK_MAX, name) for f_idx, name in enumerate(fish_names)]
    raw_rows: dict[str, dict] = {}
    all_finite = True
    selfcheck_all_pass = True

    if workers == 1 or len(payloads) <= 1:
        for payload in payloads:
            out = _eval_fish_worker(payload)
            row = out["row"]
            name = str(row["name"])
            raw_rows[name] = row
            all_finite = all_finite and bool(out["all_finite"])
            selfcheck_all_pass = selfcheck_all_pass and bool(out["device_selfcheck_all_pass"])
            print(f"[Z-P0-D1] {name} evaluated in {row['elapsed_s']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as pool:
            futures = {pool.submit(_eval_fish_worker, pl): pl[3] for pl in payloads}
            for fut in as_completed(futures):
                out = fut.result()
                row = out["row"]
                name = str(row["name"])
                raw_rows[name] = row
                all_finite = all_finite and bool(out["all_finite"])
                selfcheck_all_pass = selfcheck_all_pass and bool(out["device_selfcheck_all_pass"])
                print(f"[Z-P0-D1] {name} evaluated in {row['elapsed_s']:.1f}s", flush=True)

    rows = {name: raw_rows[name] for name in fish_names if name in raw_rows}
    if not all_finite:
        raise RuntimeError("non-finite value encountered during run")
    if not selfcheck_all_pass:
        raise RuntimeError("device self-check failure during run")
    finished = datetime.now(timezone.utc).isoformat()
    payload = _result_payload(rows, started, finished, all_finite, selfcheck_all_pass, len(fish_names))
    if payload["analysis"]["invariants"]["n_fish"] != len(fish_names):
        payload["complete"] = False
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    _atomic_write_json(output, encoded)
    print(
        f"[Z-P0-D1] fish={len(rows)}/{len(fish_names)} complete={payload['complete']} "
        f"runtime={time.perf_counter() - t0:.1f}s archived={output.name}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["selftest", "pilot", "run"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fish", type=int, default=None, help="single-fish pilot index (1-based)")
    ap.add_argument("--members", type=int, default=None, help="pilot-only bank size cap")
    args = ap.parse_args()

    if args.mode == "selftest":
        protocol = check_protocol_frozen()
        print(f"[Z-P0-D1] protocol: FROZEN sha256={PROTOCOL_SHA256}")
        print(f"[Z-P0-D1] schema: {protocol['schema']}")
        print(f"[Z-P0-D1] n_fish: {len(protocol['fish'])}; d1: {protocol['d1']}")
        return

    protocol = check_protocol_frozen()
    if args.mode == "pilot":
        _run_pilot(protocol, args)
        return
    if args.mode == "run":
        if args.fish is not None:
            raise SystemExit("run mode evaluates all protocol fish; --fish is pilot-only")
        if args.members is not None:
            raise SystemExit("run mode always uses the full 4096-member bank; --members is pilot-only")
        _run_all(protocol, args)
        return


if __name__ == "__main__":
    main()
