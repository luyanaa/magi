"""Independent G1-G7 validation suite for Z-External-E3 (ZAPBench geometry and noise attribution)."""
from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e3_zapbench_common as e3c
from experiments.magi_hg_round import z_p0_c5_stable_routing_model as c5m


def main() -> int:
    e3c.configure_single_thread()
    pins = e3c.verify_all_pins()
    pctx = e3c.check_protocol()
    e3c.check_json_no_nonfinite_tokens(e3c.RESULTS_PATH)
    res = json.loads(e3c.RESULTS_PATH.read_text(encoding="utf-8"))

    geom_data = e3c.load_zapbench_geometry_and_ids()
    suite = e3c.build_spatial_suite(geom_data)
    gates: dict[str, dict[str, Any]] = {}

    # G1
    gates["G1_offline_pins_and_no_taxis_ok"] = {
        "pass": bool(
            pins["all_verified"]
            and res.get("taxis_accessed") is False
            and res.get("network_downloads") == 0
            and res.get("taxis_deferred_until_final_rule_freeze") is True
        ),
        "taxis_accessed": bool(res.get("taxis_accessed")),
        "network_downloads": int(res.get("network_downloads", -1)),
    }

    # G2
    sha_ok = True
    shared_ok = True
    for gk, parc in suite.items():
        meta = res["geometry_meta"]["parcellations"].get(gk, {})
        if meta.get("assignment_sha256") != parc["assignment_sha256"]:
            sha_ok = False
        if gk in ("G_km_76_19", "G_axis_grid_38_19", "G_rand_38_19"):
            if not np.array_equal(parc["probe_labels"], suite["primary"]["probe_labels"]):
                shared_ok = False
    gates["G2_geometries_disjoint_and_protocol_ok"] = {
        "pass": bool(
            pctx["ok"]
            and res.get("protocol_body_sha256") == pctx["protocol_body_sha256"]
            and geom_data["overlap_count"] == 0
            and sha_ok
            and shared_ok
        ),
        "protocol_ok": bool(pctx["ok"]),
        "overlap_count": int(geom_data["overlap_count"]),
        "geom_sha_ok": sha_ok,
        "shared_probe_ok": shared_ok,
    }

    # G3
    chk = res["checks"]
    mo = chk["math_oracles"]
    er = chk["e1_repro"]
    gates["G3_math_oracles_and_e1_repro_ok"] = {
        "pass": bool(mo.get("all_ok") and er.get("ok")),
        "math_oracles_all_ok": bool(mo.get("all_ok")),
        "e1_repro_ok": bool(er.get("ok")),
        "e1_repro_max_abs_err": float(er.get("max_abs_err", float("inf"))),
    }

    # G4 & G5
    g4_list = chk["g4_causal_perturbation"]
    g4_ok = bool(len(g4_list) == 4 and all(x.get("bit_exact") and x.get("max_abs_err") == 0.0 for x in g4_list))
    gates["G4_causal_prefix_invariance_ok"] = {
        "pass": g4_ok,
        "n_checks": len(g4_list),
        "max_abs_err": float(max(x["max_abs_err"] for x in g4_list)),
    }
    g5_list = chk["g5_context_invariance"]
    g5_ok = bool(len(g5_list) == 2 and all(x.get("bit_exact") and x.get("max_abs_err") == 0.0 for x in g5_list))
    gates["G5_context_invariance_ok"] = {
        "pass": g5_ok,
        "n_checks": len(g5_list),
        "max_abs_err": float(max(x["max_abs_err"] for x in g5_list)),
    }

    # G6: SPD noise & Ridge cov & strict finite
    min_noise_eig = float("inf")
    min_ridge_eig = float("inf")
    n_main_sl = 0
    for gk in e3c.GEOMETRY_ORDER:
        for cid in e3c.CONDITIONS:
            row = res["geometries"].get(gk, {}).get(cid)
            if row is None:
                continue
            for skey in e3c.SLICE_KEYS:
                sl = row["slices"][skey]
                n_main_sl += 1
                min_noise_eig = min(min_noise_eig, float(sl["noise_min_eig"]))
                for win in ("primary", "tail"):
                    for ra in e3c.M5_RIDGE_ARMS:
                        for ks in [str(k) for k in e3c.M5_K_GRID]:
                            min_ridge_eig = min(min_ridge_eig, float(sl["M5"][win][ra][ks]["cov_min_eig"]))
    n_sp_jobs = 0
    for gk in e3c.M4_NEW_GEOMS:
        for cid in e3c.CONDITIONS:
            row = res["spatial_geometries"].get(gk, {}).get(cid)
            if row is None:
                continue
            n_sp_jobs += 1
            min_noise_eig = min(min_noise_eig, float(row["noise_min_eig"]))

    c5m.assert_all_finite(res)
    gates["G6_spd_noise_and_finite_ok"] = {
        "pass": bool(min_noise_eig > 0.0 and min_ridge_eig > 0.0 and res.get("all_finite") is True),
        "min_noise_eig": float(min_noise_eig),
        "min_ridge_cov_eig": float(min_ridge_eig),
        "all_finite": True,
    }

    # G7: complete grid
    gates["G7_complete_grid_ok"] = {
        "pass": bool(n_main_sl == 32 and n_sp_jobs == 32),
        "n_main_slices": int(n_main_sl),
        "expected_main_slices": 32,
        "n_spatial_jobs": int(n_sp_jobs),
        "expected_spatial_jobs": 32,
    }

    all_pass = all(bool(g["pass"]) for g in gates.values())
    val_out: dict[str, Any] = {
        "schema": e3c.SCHEMA_VALIDATION,
        "lane": pctx["protocol"]["lane"],
        "baseline_commit": e3c.BASELINE_COMMIT,
        "created_utc": e3c.utc_now_iso(),
        **e3c.GOVERNANCE_FLAGS,
        "protocol_sha256": pctx["protocol_sha256"],
        "protocol_body_sha256": pctx["protocol_body_sha256"],
        "results_sha256": e3c.sha256_file(e3c.RESULTS_PATH),
        "all_pass": bool(all_pass),
        "n_gates_pass": int(sum(1 for g in gates.values() if g["pass"])),
        "n_gates_total": int(len(gates)),
        "gates": gates,
        "all_finite": True,
    }
    sha = e3c.write_json_strict_atomic(e3c.VALIDATION_PATH, val_out)
    print(f"validation all_pass={all_pass} ({val_out['n_gates_pass']}/{val_out['n_gates_total']}) sha256={sha}")
    for gk, gv in gates.items():
        print(f"  {gk}: {'PASS' if gv['pass'] else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
