"""Independent G1-G6 verification suite for Z-External-E1 (ZAPBench rule-level transfer)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e1_zapbench_common as e1c
from experiments.magi_hg_round import z_external_e1_zapbench_model as e1m
from experiments.magi_hg_round import z_p0_c5_stable_routing_model as c5m


def run_validation() -> dict[str, Any]:
    e1m.configure_single_thread()
    gates: dict[str, dict[str, Any]] = {}

    # G1: offline pins and no taxis access
    pin_audit = e1c.verify_parent_and_cache_pins()
    protocol = e1c.load_and_verify_protocol(e1c.PROTOCOL_PATH)
    e1c.check_json_no_nonfinite_tokens(e1c.RESULTS_PATH)
    results = json.loads(e1c.RESULTS_PATH.read_text(encoding="utf-8"))
    proto_file_sha = e1c.sha256_file(e1c.PROTOCOL_PATH)
    res_file_sha = e1c.sha256_file(e1c.RESULTS_PATH)

    g1_ok = (
        bool(pin_audit["all_verified"])
        and results.get("taxis_accessed") is False
        and results.get("network_downloads") == 0
        and protocol.get("taxis_accessed") is False
        and protocol.get("network_downloads") == 0
        and e1c.FORBIDDEN_CONDITION_ID not in protocol["data"]["conditions"]
        and results.get("protocol_sha256") == proto_file_sha
        and results.get("protocol_body_sha256") == protocol["protocol_body_sha256"]
        and pin_audit["contract_sha256"] == protocol["parents"]["zapbench_contract_sha256"]
        and all(
            pin_audit["parent_shas"][k]["actual"] == v
            for k, v in protocol["parents"]["zmap_parent_shas"].items()
        )
        and all(
            pin_audit["cache_shas"][k]["actual"] == v
            for k, v in protocol["parents"]["zapbench_cache_shas"].items()
        )
        and all(
            pin_audit["dev_npy_array_sha256"][k] == v
            for k, v in protocol["parents"]["zapbench_dev_npy_array_sha256"].items()
        )
    )
    gates["G1_offline_pins_and_no_taxis_ok"] = {
        "pass": bool(g1_ok),
        "n_parent_shas": int(len(pin_audit["parent_shas"])),
        "n_cache_shas": int(len(pin_audit["cache_shas"])),
        "n_dev_npy_shas": int(len(pin_audit["dev_npy_array_sha256"])),
        "contract_sha256": pin_audit["contract_sha256"],
        "taxis_accessed": bool(results.get("taxis_accessed")),
        "network_downloads": int(results.get("network_downloads", -1)),
    }

    # G2: geometry disjointness, non-empty parcels, reproducible SHA, protocol & doc SHAs, no nonfinite tokens
    geom_data = e1c.load_zapbench_geometry_and_ids()
    parc_checks: dict[str, dict[str, Any]] = {}
    g2_parc_ok = True
    parc_pri = None
    for gkey in e1c.GEOMETRY_ORDER:
        parc = e1c.build_geometry_parcellation(
            geom_data["anchor_xyz"], geom_data["probe_xyz"], e1c.GEOMETRY_SEEDS[gkey]
        )
        if gkey == "primary":
            parc_pri = parc
        archived = results["geometry_meta"]["parcellations"][gkey]
        match = (
            parc["assignment_sha256"] == archived["assignment_sha256"]
            and parc["anchor_counts"]["min"] > 0
            and parc["probe_counts"]["min"] > 0
            and parc["activity_free"] is True
        )
        g2_parc_ok = g2_parc_ok and match
        parc_checks[gkey] = {
            "assignment_sha256": parc["assignment_sha256"],
            "match_archived": bool(match),
            "anc_min": parc["anchor_counts"]["min"],
            "prb_min": parc["probe_counts"]["min"],
        }
    g2_docs_ok = all(
        pin_audit["prereg_doc_shas"][k]["actual"] == v
        for k, v in protocol["parents"]["prereg_doc_shas"].items()
    )
    g2_ok = (
        geom_data["overlap_count"] == 0
        and results["geometry_meta"]["overlap_count"] == 0
        and g2_parc_ok
        and g2_docs_ok
    )
    gates["G2_geometry_disjoint_and_protocol_ok"] = {
        "pass": bool(g2_ok),
        "anchor_probe_overlap": int(geom_data["overlap_count"]),
        "parcellations": parc_checks,
        "prereg_doc_shas_ok": bool(g2_docs_ok),
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "no_nonfinite_tokens": True,
    }

    # G3: archived causal checks + independent replay on 00/primary_b180_m16
    g3_arch = results["checks"]["g3_causal_perturbation"]
    g3_arch_ok = len(g3_arch) >= 4 and all(
        bool(x["bit_exact"]) and float(x["max_abs_err"]) == 0.0 for x in g3_arch
    )
    raw_pri = e1c.load_parceled_conditions(e1c.CACHE_DIR, parc_pri, min_frames=540)
    g3_ind = e1m.run_causal_perturbation_check(0, "00", raw_pri, "primary_b180_m16", protocol)
    g3_ok = g3_arch_ok and bool(g3_ind["bit_exact"]) and float(g3_ind["max_abs_err"]) == 0.0
    gates["G3_causal_prefix_invariance_ok"] = {
        "pass": bool(g3_ok),
        "archived_count": int(len(g3_arch)),
        "archived_max_abs_err": float(max(float(x["max_abs_err"]) for x in g3_arch)),
        "independent_replay_00_primary": {
            "max_abs_err": float(g3_ind["max_abs_err"]),
            "bit_exact": bool(g3_ind["bit_exact"]),
        },
    }

    # G4: H0 sequential-vs-parallel bitwise context invariance
    g4_arch = results["checks"]["g4_h0_context_invariance"]
    g4_ok = len(g4_arch) >= 2 and all(
        bool(x["bit_exact"]) and float(x["max_abs_err"]) == 0.0 for x in g4_arch
    )
    gates["G4_h0_context_invariance_ok"] = {
        "pass": bool(g4_ok),
        "archived_count": int(len(g4_arch)),
        "max_abs_err": float(max(float(x["max_abs_err"]) for x in g4_arch)),
        "conditions": [x["cid"] for x in g4_arch],
    }

    # G5: backbone diagonality and finiteness across all 8 x 2 x 2 = 32 slices
    c5m.assert_all_finite(results)
    n_diag_ok = 0
    n_total_slices = 0
    for gkey in e1c.GEOMETRY_ORDER:
        for cid in e1c.CONDITIONS:
            row = results["geometries"][gkey][cid]
            for skey in e1c.SLICE_KEYS:
                n_total_slices += 1
                if bool(row["slices"][skey]["r_a3_is_diagonal"]):
                    n_diag_ok += 1
    g5_ok = n_total_slices == 32 and n_diag_ok == 32
    gates["G5_backbone_diagonality_and_finite_ok"] = {
        "pass": bool(g5_ok),
        "n_total_slices": int(n_total_slices),
        "n_diag_ok": int(n_diag_ok),
        "all_finite": True,
    }

    # G6: complete grid check
    missing: list[str] = []
    t1_ks = [str(k) for k in e1c.TRACK1_K_GRID]
    t2_ks = [str(k) for k in e1c.TRACK2_K_GRID]
    for gkey in e1c.GEOMETRY_ORDER:
        gmap = results["geometries"].get(gkey, {})
        for cid in e1c.CONDITIONS:
            if cid not in gmap:
                missing.append(f"{gkey}.{cid}")
                continue
            for skey in e1c.SLICE_KEYS:
                sl = gmap[cid].get("slices", {}).get(skey)
                if sl is None:
                    missing.append(f"{gkey}.{cid}.{skey}")
                    continue
                t1 = sl.get("track1", {})
                for arm in e1c.TRACK1_ARMS:
                    for ks in t1_ks:
                        if ks not in t1.get("arms", {}).get(arm, {}):
                            missing.append(f"{gkey}.{cid}.{skey}.t1.{arm}.{ks}")
                for rk in e1c.TRACK1_READOUTS:
                    for ks in t1_ks:
                        if ks not in t1.get("readouts", {}).get(rk, {}):
                            missing.append(f"{gkey}.{cid}.{skey}.ro.{rk}.{ks}")
                t2 = sl.get("track2", {})
                for wkey in ("primary", "tail"):
                    warms = t2.get(wkey, {}).get("arms", {})
                    for arm in e1c.TRACK2_TSELECT_ARMS:
                        for ks in t2_ks:
                            if ks not in warms.get(arm, {}):
                                missing.append(f"{gkey}.{cid}.{skey}.t2.{wkey}.{arm}.{ks}")
                    for arm in e1c.TRACK2_TUTILIZE_ARMS:
                        if "38" not in warms.get(arm, {}):
                            missing.append(f"{gkey}.{cid}.{skey}.t2.{wkey}.{arm}.38")
                he4 = t2.get("he4", {})
                for hk in ("he4_warmup_prefix", "he4_epoch_mirror"):
                    if hk not in he4:
                        missing.append(f"{gkey}.{cid}.{skey}.t2.he4.{hk}")
    g6_ok = len(missing) == 0
    gates["G6_complete_grid_ok"] = {
        "pass": bool(g6_ok),
        "n_missing": int(len(missing)),
        "missing_sample": missing[:20],
    }

    all_pass = all(bool(g["pass"]) for g in gates.values())
    val_out: dict[str, Any] = {
        "schema": e1c.SCHEMA_VALIDATION,
        "lane": protocol["lane"],
        "created_utc": e1c.utc_now_iso(),
        **e1c.GOVERNANCE_FLAGS,
        "protocol_sha256": proto_file_sha,
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "results_sha256": res_file_sha,
        "all_pass": bool(all_pass),
        "n_gates_pass": int(sum(1 for g in gates.values() if g["pass"])),
        "n_gates_total": int(len(gates)),
        "gates": gates,
    }
    c5m.assert_all_finite(val_out)
    vsha = e1c.write_json_strict(e1c.VALIDATION_PATH, val_out)
    print(f"validation all_pass={all_pass} ({val_out['n_gates_pass']}/{val_out['n_gates_total']}) sha256={vsha}")
    for gk, gv in gates.items():
        print(f"  {gk}: {'PASS' if gv['pass'] else 'FAIL'}")
    return val_out


def main() -> int:
    val_out = run_validation()
    return 0 if val_out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
