"""Sealed Wave-3B Z-P0-C2 runner: mismatch-aware active sensor selection on 22 Borealis v1.1 fish."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_p0_c2_mismatch_selection_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_p0_c2_mismatch_selection_v1_protocol.json"
PROTOCOL_SHA256 = "4b8b50958849dbd8c6d8c617e9c0fa981e0ceebc60abd2a6140f21a685a000d5"
PINNED_PARENTS = {
    "results/magi_hg/zmap_v1_protocol.json": "89715fed52d7c427163319f96a346728d9fb35514155c71147645997ad6963b6",
    "results/magi_hg/zmap_v1_results.json": "e200f8ae256d84c156dcbd75dbfe5a75db4f2751c0056d435bcaf7896afef280",
    "results/magi_hg/z_pool_gen3_c1_v1_protocol.json": "1b263569e9946a4480de9b7a16369caa29d0f565e9e1fc45ca05e5eb6d3a9e76",
    "results/magi_hg/z_pool_gen3_c1_v1_results.json": "ccfc7ad53e74f5dc6165f3f43f88c76e35791c446c95b0dbb1a2cc49987c94c3",
    "results/magi_hg/z_pool_gen3_c2_v1_protocol.json": "038e9c8513670b27db63ade87f6bac3cf8d8383920ce65182b1c27eef37cff94",
    "results/magi_hg/z_pool_gen3_c2_v1_results.json": "5488c8ece7495f8002fcf3f99b00d0cafeaedaa3fe7248b2f71a99e09b19270a",
    "results/magi_hg/z_pool_gen3_c3_v1_protocol.json": "26bd1b48aa19a725be99eb6173f0787dbf02f7177a13f585e65dd3af8062dea4",
    "results/magi_hg/z_pool_gen3_c3_v1_results.json": "1367abf2a74c3f79e5b07fcacc9d2dcd9efda1fc2dffe9be53a3c7e5a2d109cc",
    "results/magi_hg/z_pool_sync_interface_v1_results.json": "6313e1a06f803b764a442d08254c51edc0de7e38f6cf7ae8930b4e37e2bdaece",
    "results/magi_hg/z_observation_scaling_v1_results.json": "e5d742aaef77737508dcc339a0ca70ae8a0aca2b9538f95115d920bfe9388a2b",
    "results/magi_hg/z_robust_t5_v1_results.json": "a62dd1fcbf49e7fd93e38c43e50ebd12155f4abd2b6b418296b75aa3a1610da5",
    "results/magi_hg/z_robust_obs_scaling_v1_results.json": "376d4c3cf74b09aed3d6309d305477c54473751e209dace712ed95961baf4427",
    "results/magi_hg/z_p0_c1_mismatch_attr_v1_protocol.json": "ad1080a49ea61a24954f62173f84b57aa5ef387f792d55272632adfc6716272d",
    "results/magi_hg/z_p0_c1_mismatch_attr_v1_results.json": "bf9890bf10e22d6a03edf9ec649de70344cc00cec95f2e726ad8e9ba4e8063c4",
}


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def read_protocol() -> dict:
    return json.loads(_pinned(ROOT / PROTOCOL_PATH, PROTOCOL_SHA256))


def _runtime() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "h5py")},
    }


def selftest() -> dict:
    read_protocol()
    validation = z_p0_c2_mismatch_selection_model.synthetic_validation()
    return {
        "schema": "magi_hg.z_p0_c2_mismatch_selection.selftest.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "synthetic": validation,
    }


def _ingest_pinned(cache: Path, protocol: dict) -> tuple[dict, dict, dict, dict, dict, dict, dict]:
    if not cache.is_dir() or cache.is_symlink():
        raise FileNotFoundError(f"Pinned local Z-map cache is unavailable: {cache}")
    loaded = {rel: _pinned(ROOT / rel, dig) for rel, dig in PINNED_PARENTS.items()}
    parent = json.loads(loaded["results/magi_hg/zmap_v1_protocol.json"].decode("utf-8"))
    c3_results = json.loads(loaded["results/magi_hg/z_pool_gen3_c3_v1_results.json"].decode("utf-8"))
    obs_results = json.loads(loaded["results/magi_hg/z_observation_scaling_v1_results.json"].decode("utf-8"))
    c1_results = json.loads(loaded["results/magi_hg/z_p0_c1_mismatch_attr_v1_results.json"].decode("utf-8"))

    from experiments.zebrafish_v2_round import zmap, zmap_intake

    if zmap.read_protocol()["source"] != parent["source"]:
        raise ValueError("Parent protocol source changed")
    records, panel, evidence = zmap_intake.ingest(cache.resolve(strict=True), parent)
    if not evidence["geometry_pass"] or len(records) != 22 or set(records) != set(protocol["fish"]):
        raise ValueError("Z-map admission mismatch")
    admission = {
        "cache": {"name": protocol["data"]["cache_name"], "fetch_attempted": False},
        "pinned_inputs": evidence["pinned_inputs"],
        "geometry_pass": evidence["geometry_pass"],
    }
    return records, panel, admission, parent, c3_results, obs_results, c1_results


def execute(
    cache: Path,
    max_fish: int | None = None,
    dry_run: bool = False,
    workers: int = 2,
    store_dir: Path | None = None,
    params_from: Path | None = None,
    results_out: Path | None = None,
) -> None:
    protocol = read_protocol()
    if params_from is not None and store_dir is not None:
        raise ValueError("--params-store and --params-from are mutually exclusive")
    output = Path(results_out) if results_out is not None else (ROOT / protocol["artifacts"]["results"])
    write_archive = results_out is not None or (store_dir is None and params_from is None)
    if write_archive and not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")
    started = datetime.now(timezone.utc).isoformat()
    records, panel, admission, parent_protocol, c3_results, obs_results, c1_results = _ingest_pinned(cache, protocol)
    max_workers = 1 if (max_fish is not None and int(max_fish) <= 1) else max(1, int(workers))
    analysis = z_p0_c2_mismatch_selection_model.run_analysis(
        records, panel, protocol, parent_protocol, c3_results, obs_results, c1_results,
        cache.resolve(strict=True), admission=admission, max_fish=max_fish, max_workers=max_workers,
        store_dir=None if store_dir is None else Path(store_dir),
        params_from=None if params_from is None else Path(params_from),
    )
    if store_dir is not None:
        from . import z_param_store as zstore

        fish_names = list(protocol["fish"] if max_fish is None else protocol["fish"][: int(max_fish)])
        n_written = len(fish_names)
        bundles = {}
        for f_idx in range(n_written):
            bundles[str(f_idx)] = {
                "file": f"bundle_f{f_idx:02d}.npz",
                "sha256": zstore.bundle_sha256(store_dir, f_idx),
            }
        runner_sha = {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_p0_c2_mismatch_selection_model.__file__)
        }
        zstore.write_manifest(
            store_dir,
            {
                "experiment": "z_p0_c2_mismatch_selection",
                "protocol_path": PROTOCOL_PATH,
                "protocol_sha256": PROTOCOL_SHA256,
                "pinned_parents": dict(PINNED_PARENTS),
                "runner_sha256": runner_sha,
                "n_fish": n_written,
                "fish": fish_names,
                "bundles": bundles,
                "created_utc": started,
            },
        )
        print(f"[Z-P0-C2] param store written: {store_dir} (fish={n_written})", flush=True)
    finished = datetime.now(timezone.utc).isoformat()
    result = {
        "schema": "magi_hg.z_p0_c2_mismatch_selection.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "admission": admission,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_p0_c2_mismatch_selection_model.__file__)
        },
        "analysis": analysis,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if dry_run:
        prim = analysis["summary_policies"]["primary_b180_m16"]
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "invariants": analysis["invariants"],
                    "primary_k24": {
                        bb: {
                            p: {
                                mk: prim[bb][p]["24"][mk]["mean"]
                                for mk in ("online_r_real", "gap30_r_real", "dropout_online_r_real", "spon_joint_nll")
                            }
                            for p in ("fixed_random", "std_riccati", "joint_est_sync", "mis_diag_lam1", "mis_full_lam1", "mis_full_drop", "sched_mis_switch")
                        }
                        for bb in protocol["model"]["selection"]["backbones"]
                    },
                    "k_auto": {
                        bb: {
                            mk: prim[bb]["mis_full_auto"]["k_auto"][mk]["mean"]
                            for mk in ("k_auto", "online_r_real", "gap30_r_real", "spon_joint_nll")
                        }
                        for bb in protocol["model"]["selection"]["backbones"]
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return
    if write_archive:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(
            f"[Z-P0-C2] fish={analysis['invariants']['scored_fish']}; complete={analysis['invariants']['complete']}; archived {output.name}",
            flush=True,
        )
    else:
        print(
            f"[Z-P0-C2] fish={analysis['invariants']['scored_fish']}; complete={analysis['invariants']['complete']}; "
            "results JSON skipped (no --results-out)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    run = sub.add_parser("run")
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--max-fish", type=int, default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--params-store", type=Path, default=None, help="extraction mode: write frozen param store here")
    run.add_argument("--params-from", type=Path, default=None, help="replay mode: load frozen params instead of fitting")
    run.add_argument("--results-out", type=Path, default=None, help="override results JSON output path (also enables archive write in store/replay modes)")
    args = parser.parse_args()
    if args.command == "selftest":
        print(json.dumps(selftest(), ensure_ascii=False, allow_nan=False, indent=2))
    else:
        execute(
            args.cache.resolve(),
            max_fish=args.max_fish,
            dry_run=bool(args.dry_run),
            workers=int(args.workers),
            store_dir=None if args.params_store is None else args.params_store.resolve(),
            params_from=None if args.params_from is None else args.params_from.resolve(),
            results_out=None if args.results_out is None else args.results_out.resolve(),
        )


if __name__ == "__main__":
    main()
