"""Runner for Z-External-E1 (ZAPBench rule-level cross-dataset transfer validation)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e1_zapbench_common as e1c
from experiments.magi_hg_round import z_external_e1_zapbench_model as e1m
from experiments.magi_hg_round import z_p0_c5_stable_routing_model as c5m

N_WORKERS = 4
G3_CONDITIONS: tuple[str, ...] = ("00", "08")
G4_CONDITIONS: tuple[str, ...] = ("00", "08")


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    e1m.configure_single_thread()


def _eval_worker(payload: tuple[int, str, dict[str, Any], str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    cond_idx, cid, raw_by_cond, geom_key, parcellation, protocol = payload
    return e1m.evaluate_condition(cond_idx, cid, raw_by_cond, geom_key, parcellation, protocol)


def _prepare_geometries(cache_dir: Path = e1c.CACHE_DIR) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    geom_data = e1c.load_zapbench_geometry_and_ids(cache_dir=cache_dir)
    parc_by_geom: dict[str, dict[str, Any]] = {}
    raw_by_geom: dict[str, dict[str, Any]] = {}
    for gkey in e1c.GEOMETRY_ORDER:
        seed = int(e1c.GEOMETRY_SEEDS[gkey])
        parc = e1c.build_geometry_parcellation(geom_data["anchor_xyz"], geom_data["probe_xyz"], seed)
        parc_by_geom[gkey] = parc
        raw_by_geom[gkey] = e1c.load_parceled_conditions(cache_dir, parc, min_frames=540)
    return geom_data, parc_by_geom, raw_by_geom


def _parcellation_meta(parc: dict[str, Any]) -> dict[str, Any]:
    return {
        "geom_seed": int(parc["geom_seed"]),
        "assignment_sha256": str(parc["assignment_sha256"]),
        "activity_free": bool(parc["activity_free"]),
        "anchor_counts": parc["anchor_counts"],
        "probe_counts": parc["probe_counts"],
    }


def run_selftest() -> int:
    t0 = time.time()
    e1m.configure_single_thread()
    print("[selftest] verifying parent/doc/cache/array SHA pins...", flush=True)
    pin_audit = e1c.verify_parent_and_cache_pins()
    assert pin_audit["all_verified"] is True

    print("[selftest] checking geometry disjointness and kmeans2 determinism...", flush=True)
    geom_data = e1c.load_zapbench_geometry_and_ids()
    assert geom_data["overlap_count"] == 0
    for gkey in e1c.GEOMETRY_ORDER:
        seed = int(e1c.GEOMETRY_SEEDS[gkey])
        p1 = e1c.build_geometry_parcellation(geom_data["anchor_xyz"], geom_data["probe_xyz"], seed)
        p2 = e1c.build_geometry_parcellation(geom_data["anchor_xyz"], geom_data["probe_xyz"], seed)
        assert p1["assignment_sha256"] == p2["assignment_sha256"], f"Non-deterministic kmeans2 for {gkey}"
        print(
            f"  {gkey} seed={seed}: sha={p1['assignment_sha256'][:12]} "
            f"anc={p1['anchor_counts']['min']}/{p1['anchor_counts']['median']}/{p1['anchor_counts']['max']} "
            f"prb={p1['probe_counts']['min']}/{p1['probe_counts']['median']}/{p1['probe_counts']['max']}",
            flush=True,
        )

    protocol = e1c.build_protocol_dict()
    parc_pri = e1c.build_geometry_parcellation(
        geom_data["anchor_xyz"], geom_data["probe_xyz"], e1c.GEOMETRY_SEEDS["primary"]
    )
    raw_pri = e1c.load_parceled_conditions(e1c.CACHE_DIR, parc_pri, min_frames=540)

    print("[selftest] checking G3 causal prefix invariance on condition 00 (gain)...", flush=True)
    for skey in e1c.SLICE_KEYS:
        res_g3 = e1m.run_causal_perturbation_check(0, "00", raw_pri, skey, protocol)
        print(
            f"  G3 00/{skey}: max_abs_err={res_g3['max_abs_err']} bit_exact={res_g3['bit_exact']} "
            f"n_mismatches={res_g3['n_mismatches']}",
            flush=True,
        )
        if not res_g3["bit_exact"]:
            print("  first mismatch:", res_g3["mismatches"][:5], flush=True)
            return 1

    print(f"[selftest] PASS in {time.time() - t0:.2f}s", flush=True)
    return 0


def run_smoke() -> int:
    t0 = time.time()
    e1m.configure_single_thread()
    e1c.verify_parent_and_cache_pins()
    protocol = e1c.build_protocol_dict()
    geom_data = e1c.load_zapbench_geometry_and_ids()
    parc_pri = e1c.build_geometry_parcellation(
        geom_data["anchor_xyz"], geom_data["probe_xyz"], e1c.GEOMETRY_SEEDS["primary"]
    )
    raw_pri = e1c.load_parceled_conditions(e1c.CACHE_DIR, parc_pri, min_frames=540)

    smoke_cids = ("00", "08")
    payloads = [
        (e1c.CONDITIONS.index(cid), cid, raw_pri, "primary", parc_pri, protocol)
        for cid in smoke_cids
    ]
    print(f"[smoke] running {smoke_cids} in parallel (workers=2)...", flush=True)
    t_par = time.time()
    par_rows: dict[str, dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx, initializer=_worker_init) as ex:
        futs = [ex.submit(_eval_worker, p) for p in payloads]
        for fut in as_completed(futs):
            row = fut.result()
            par_rows[row["cid"]] = row
    par_wall = time.time() - t_par

    for cid in smoke_cids:
        row = par_rows[cid]
        sl = row["slices"]["primary_b180_m16"]
        a0_38 = sl["track1"]["arms"]["A0"]["38"]["online_r_real"]
        a3_38 = sl["track1"]["arms"]["A3"]["38"]["online_r_real"]
        b0_p = sl["track2"]["primary"]["arms"]["C5-B0"]["38"]["online_r_real"]
        b1_p = sl["track2"]["primary"]["arms"]["C5-B1"]["38"]["online_r_real"]
        b0_t = sl["track2"]["tail"]["arms"]["C5-B0"]["38"]["online_r_real"]
        b1_t = sl["track2"]["tail"]["arms"]["C5-B1"]["38"]["online_r_real"]
        print(
            f"  {cid} ({row['condition_name']}): elapsed={row['elapsed_s']:.2f}s "
            f"(fit={sl['timing']['fit_s']:.1f}s sl={sl['timing']['total_slice_s']:.1f}s) "
            f"d1_r={sl['d1_meta']['r_d1']:.5g} n_pos={sl['n_pos']} "
            f"A0_38={a0_38:.4f} A3_38={a3_38:.4f} "
            f"B0_p={b0_p:.4f} B1_p={b1_p:.4f} B0_t={b0_t:.4f} B1_t={b1_t:.4f} "
            f"r_a3_diag={sl['r_a3_is_diagonal']} "
            f"om_med_lit={sl['track2']['weights']['om_med_literal_38ch']:.4g}",
            flush=True,
        )

    print("[smoke] checking G4 sequential-vs-parallel bitwise invariance...", flush=True)
    for cid in smoke_cids:
        seq_row = e1m.evaluate_condition(e1c.CONDITIONS.index(cid), cid, raw_pri, "primary", parc_pri, protocol)
        cmp_res = c5m.recursive_compare(
            par_rows[cid],
            seq_row,
            path=f"g4.{cid}",
            skip_keys=("elapsed_s", "fit_s", "total_slice_s", "timing"),
        )
        print(f"  G4 {cid}: max_abs_err={cmp_res['max_abs_err']} bit_exact={cmp_res['bit_exact']}", flush=True)
        if not cmp_res["bit_exact"]:
            print("  first mismatch:", cmp_res["mismatches"][:5], flush=True)
            return 1

    print("[smoke] checking G3 causal perturbation on 00 & 08 (primary_b180_m16)...", flush=True)
    for cid in smoke_cids:
        res_g3 = e1m.run_causal_perturbation_check(e1c.CONDITIONS.index(cid), cid, raw_pri, "primary_b180_m16", protocol)
        print(f"  G3 {cid}: max_abs_err={res_g3['max_abs_err']} bit_exact={res_g3['bit_exact']}", flush=True)
        if not res_g3["bit_exact"]:
            print("  first mismatch:", res_g3["mismatches"][:5], flush=True)
            return 1

    max_cond_s = max(r["elapsed_s"] for r in par_rows.values())
    est_full_min = (max_cond_s * 16.0 / float(N_WORKERS)) / 60.0
    print(
        f"[smoke] PASS par_wall={par_wall:.2f}s total={time.time() - t0:.2f}s "
        f"projected_full_16jobs_4workers≈{est_full_min:.1f} min",
        flush=True,
    )
    return 0


def run_full() -> int:
    t_start = time.time()
    e1m.configure_single_thread()
    print("[full] verifying protocol and all SHA pins...", flush=True)
    protocol = e1c.load_and_verify_protocol(e1c.PROTOCOL_PATH)
    pin_audit = e1c.verify_parent_and_cache_pins()
    for rel, exp in protocol["parents"]["zmap_parent_shas"].items():
        if pin_audit["parent_shas"][rel]["actual"] != exp:
            raise ValueError(f"Protocol vs disk parent SHA mismatch for {rel}")
    for rel, exp in protocol["parents"]["prereg_doc_shas"].items():
        if pin_audit["prereg_doc_shas"][rel]["actual"] != exp:
            raise ValueError(f"Protocol vs disk doc SHA mismatch for {rel}")
    for rel, exp in protocol["parents"]["zapbench_cache_shas"].items():
        if pin_audit["cache_shas"][rel]["actual"] != exp:
            raise ValueError(f"Protocol vs disk cache SHA mismatch for {rel}")

    geom_data, parc_by_geom, raw_by_geom = _prepare_geometries(e1c.CACHE_DIR)
    payloads = []
    for gkey in e1c.GEOMETRY_ORDER:
        for cond_idx, cid in enumerate(e1c.CONDITIONS):
            payloads.append((cond_idx, cid, raw_by_geom[gkey], gkey, parc_by_geom[gkey], protocol))

    print(f"[full] dispatching {len(payloads)} jobs across {N_WORKERS} spawn workers...", flush=True)
    geometries_rows: dict[str, dict[str, Any]] = {gkey: {} for gkey in e1c.GEOMETRY_ORDER}
    ctx = mp.get_context("spawn")
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx, initializer=_worker_init) as ex:
        futs = [ex.submit(_eval_worker, p) for p in payloads]
        for fut in as_completed(futs):
            row = fut.result()
            geometries_rows[row["geom_key"]][row["cid"]] = row
            done_cnt += 1
            sl = row["slices"]["primary_b180_m16"]
            print(
                f"  [{done_cnt:02d}/{len(payloads)}] {row['geom_key']}/{row['cid']} ({row['condition_name']}) "
                f"elapsed={row['elapsed_s']:.1f}s n_pos={sl['n_pos']} "
                f"r_d1={sl['d1_meta']['r_d1']:.4g} "
                f"A0_38={sl['track1']['arms']['A0']['38']['online_r_real']:.4f} "
                f"A3_38={sl['track1']['arms']['A3']['38']['online_r_real']:.4f}",
                flush=True,
            )

    # Order condition keys canonically
    for gkey in e1c.GEOMETRY_ORDER:
        geometries_rows[gkey] = {cid: geometries_rows[gkey][cid] for cid in e1c.CONDITIONS}

    # G3 causal perturbation checks on primary geometry seed
    print("[full] running G3 causal prefix perturbation checks...", flush=True)
    g3_checks: list[dict[str, Any]] = []
    for cid in G3_CONDITIONS:
        cond_idx = e1c.CONDITIONS.index(cid)
        for skey in e1c.SLICE_KEYS:
            res = e1m.run_causal_perturbation_check(cond_idx, cid, raw_by_geom["primary"], skey, protocol)
            g3_checks.append(res)
            print(f"  G3 primary/{cid}/{skey}: max_abs_err={res['max_abs_err']} bit_exact={res['bit_exact']}", flush=True)

    # G4 H0 sequential-vs-parallel bitwise replay on primary geometry seed
    print("[full] running G4 H0 sequential-vs-parallel checks...", flush=True)
    g4_checks: list[dict[str, Any]] = []
    for cid in G4_CONDITIONS:
        cond_idx = e1c.CONDITIONS.index(cid)
        seq_row = e1m.evaluate_condition(
            cond_idx, cid, raw_by_geom["primary"], "primary", parc_by_geom["primary"], protocol
        )
        cmp_res = c5m.recursive_compare(
            geometries_rows["primary"][cid],
            seq_row,
            path=f"g4.primary.{cid}",
            skip_keys=("elapsed_s", "fit_s", "total_slice_s", "timing"),
        )
        g4_checks.append(
            {
                "geom_key": "primary",
                "cid": str(cid),
                "condition_name": str(e1c.CONDITION_NAMES[cid]),
                "max_abs_err": float(cmp_res["max_abs_err"]),
                "n_mismatches": int(cmp_res["n_mismatches"]),
                "bit_exact": bool(cmp_res["bit_exact"]),
                "mismatches": cmp_res["mismatches"],
            }
        )
        print(
            f"  G4 primary/{cid}: max_abs_err={cmp_res['max_abs_err']} bit_exact={cmp_res['bit_exact']}",
            flush=True,
        )

    total_wall = time.time() - t_start
    results: dict[str, Any] = {
        "schema": e1c.SCHEMA_RESULTS,
        "lane": protocol["lane"],
        "created_utc": e1c.utc_now_iso(),
        **e1c.GOVERNANCE_FLAGS,
        "protocol_sha256": e1c.sha256_file(e1c.PROTOCOL_PATH),
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "n_workers": N_WORKERS,
        "total_wall_seconds": float(total_wall),
        "geometry_meta": {
            "overlap_count": int(geom_data["overlap_count"]),
            "segmentation_total_cells": int(geom_data["segmentation_total_cells"]),
            "voxel_scale_um": list(geom_data["voxel_scale_um"]),
            "parcellations": {gkey: _parcellation_meta(parc_by_geom[gkey]) for gkey in e1c.GEOMETRY_ORDER},
        },
        "checks": {
            "g3_causal_perturbation": g3_checks,
            "g4_h0_context_invariance": g4_checks,
        },
        "geometries": geometries_rows,
    }
    c5m.assert_all_finite(results)
    res_sha = e1c.write_json_strict(e1c.RESULTS_PATH, results)
    print(f"[full] wrote {e1c.RESULTS_PATH} sha256={res_sha} wall={total_wall:.1f}s", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-External-E1 ZAPBench runner")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--selftest", action="store_true")
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return run_selftest()
    if args.smoke:
        return run_smoke()
    return run_full()


if __name__ == "__main__":
    raise SystemExit(main())
