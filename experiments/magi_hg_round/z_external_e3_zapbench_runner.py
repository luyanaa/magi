"""Runner for Z-External-E3 (ZAPBench geometry and noise attribution, zero taxis access)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e3_zapbench_common as e3c
from experiments.magi_hg_round import z_external_e3_zapbench_noise as e3n
from experiments.magi_hg_round import z_external_e3_zapbench_ridge_route as e3r
from experiments.magi_hg_round import z_p0_c5_stable_routing_model as c5m
from experiments.magi_hg_round import z_pool_scaling_model as zps


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    e3c.configure_single_thread()


def _make_prob_normals(crn_seed: int, cond_idx: int, iv: tuple[int, int], ph: int, stride: int, n_es: int, n_held: int) -> dict[int, np.ndarray]:
    orig = zps.origins(iv, int(iv[1]), ph, stride)
    return {
        int(o_t): np.random.default_rng([crn_seed, int(cond_idx), int(o_t)]).standard_normal((4, n_es, ph * n_held))
        for o_t in orig
    }


def _evaluate_main_job(
    cond_idx: int,
    cid: str,
    raw_by_cond: dict[str, np.ndarray],
    geom_key: str,
    parc: dict[str, Any],
    protocol: dict[str, Any],
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    if ckpt_path is not None and ckpt_path.is_file():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))
    e3c.configure_single_thread()
    t0 = time.time()
    n_anc = int(parc["n_anchors"])
    n_held = int(parc["n_probes"])
    n_tot = n_anc + n_held
    clock = protocol["clock"]
    model = protocol["model"]
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]
    scale_stop = int(clock["scaling_prefix_frames"][1])
    donor_stop = int(clock["donor_frames"][1])
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_frames"])
    n_es = int(prob_cfg["energy_draws"])
    crn_seed = int(prob_cfg["crn_seed"])

    std_by_cond = {k: e3c.standardize_condition_causal_general(v, scale_stop=scale_stop) for k, v in raw_by_cond.items()}
    st = std_by_cond[cid]
    donor_stds = [std_by_cond[k] for k in e3c.CONDITIONS if k != cid]
    pop_bundle = e3c.build_loco_donor_bundle_general(donor_stds, protocol)

    pri_ivs = (
        tuple(int(v) for v in clock["primary_spon_frames"]),
        tuple(int(v) for v in clock["primary_gap_frames"]),
        tuple(int(v) for v in clock["primary_eval_frames"]),
    )
    tail_blk = tuple(int(v) for v in clock["tail_block_frames"])
    tail_ivs = (
        tuple(int(v) for v in clock["tail_spon_rel"]),
        tuple(int(v) for v in clock["tail_gap_rel"]),
        tuple(int(v) for v in clock["tail_eval_rel"]),
    )
    st_pri = st[: int(pri_ivs[0][1]) + 1]
    st_held_pri = st_pri[:, n_anc:]
    st_tail = st[int(tail_blk[0]) : int(tail_blk[1])]
    st_held_tail = st_tail[:, n_anc:]
    prob_n_pri = _make_prob_normals(crn_seed, cond_idx, pri_ivs[0], ph, stride, n_es, n_held)
    prob_n_tail = _make_prob_normals(crn_seed + 500, cond_idx, tail_ivs[0], ph, stride, n_es, n_held)

    slices_out: dict[str, Any] = {}
    for skey in e3c.SLICE_KEYS:
        ts = time.time()
        fit = e3c.fit_causal_condition_slice_general(st, pop_bundle, cond_idx, skey, protocol, n_anc, n_held, run_c5_policy=True)
        nm = e3n.fit_prefix_noise_models(
            fit["st_pre"], fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], fit["c_held_aug"],
            fit["r_d1"], fit["r_a3_cap10"], fit_r4=True, fit_r6=True,
        )
        obs_pri = st_pri[:, :n_anc] - fit["mu_b"][:n_anc]
        obs_tail = st_tail[:, :n_anc] - fit["mu_b"][:n_anc]
        mu_h = fit["mu_h"]

        n_roll = int(gen_cfg["n_rollouts"])
        len_g = int(gen_cfg["length_s"])
        rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), int(cond_idx), int(fit["b"]), 2])
        z0_aug = rng_g.standard_normal((n_roll, n_tot + int(fit["m_dim"])))
        eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot + int(fit["m_dim"])))
        er_19 = rng_g.standard_normal((n_roll, len_g, n_held))
        gen_args = (z0_aug, eq_aug, er_19, int(gen_cfg["crn_seed"]), int(cond_idx), int(fit["b"]), int(gen_cfg["acf_max_lag"]))

        m123_pri = e3n.evaluate_m1_m2_m3_window(
            obs_pri, st_held_pri, mu_h, fit, nm, pri_ivs[0], pri_ivs[1], pri_ivs[2], ph, stride, prob_n_pri,
            is_primary=True, gen_args=gen_args,
        )
        m123_tail = e3n.evaluate_m1_m2_m3_window(
            obs_tail, st_held_tail, mu_h, fit, nm, tail_ivs[0], tail_ivs[1], tail_ivs[2], ph, stride, prob_n_tail,
            is_primary=False, gen_args=None,
        )
        m5_pri = e3r.evaluate_m5_window(obs_pri, st_held_pri, mu_h, fit, nm, donor_stds, donor_stop, pri_ivs[0], pri_ivs[1], pri_ivs[2], stride)
        m5_tail = e3r.evaluate_m5_window(obs_tail, st_held_tail, mu_h, fit, nm, donor_stds, donor_stop, tail_ivs[0], tail_ivs[1], tail_ivs[2], stride)
        m6 = e3r.evaluate_m6_slice(
            fit, nm, obs_pri, st_held_pri, obs_tail, st_held_tail, mu_h, cond_idx, skey, protocol,
            pri_ivs, tail_ivs, ph, stride, prob_n_pri, prob_n_tail,
        )

        slices_out[skey] = {
            "d1_meta": fit["d1_meta"],
            "cal_a3_cap10_meta": fit["cal_a3_cap10_meta"],
            "phi_hat_summary": nm["phi_hat_summary"],
            "noise_min_eig": float(nm["min_eig_all"]),
            "noise_cal_meta": {k: v["meta"] for k, v in nm["models"].items() if v is not None},
            "M1": {"primary": m123_pri["M1"], "tail": m123_tail["M1"]},
            "M2": {"primary": m123_pri["M2"], "tail": m123_tail["M2"]},
            "M3": {"primary": m123_pri["M3"], "tail": m123_tail["M3"]},
            "M5": {"primary": m5_pri, "tail": m5_tail},
            "M6": m6,
            "timing": {"fit_s": float(fit["fit_elapsed_s"]), "total_slice_s": float(time.time() - ts)},
        }

    row = {
        "geom_key": str(geom_key),
        "geom_seed": int(parc["geom_seed"]),
        "cond_idx": int(cond_idx),
        "cid": str(cid),
        "condition_name": str(e3c.CONDITION_NAMES[cid]),
        "elapsed_s": float(time.time() - t0),
        "slices": slices_out,
    }
    c5m.assert_all_finite(row)
    if ckpt_path is not None:
        e3c.write_json_strict_atomic(ckpt_path, row)
    print(f"  [main] {geom_key}/{cid} ({row['condition_name']}) wall={row['elapsed_s']:.1f}s sm_ext={slices_out['primary_b180_m16']['noise_cal_meta']['R2_Diag_Het']['sm']}", flush=True)
    return row


def _evaluate_spatial_job(
    cond_idx: int,
    cid: str,
    raw_by_cond: dict[str, np.ndarray],
    geom_key: str,
    parc: dict[str, Any],
    protocol: dict[str, Any],
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    if ckpt_path is not None and ckpt_path.is_file():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))
    e3c.configure_single_thread()
    t0 = time.time()
    n_anc = int(parc["n_anchors"])
    n_held = int(parc["n_probes"])
    clock = protocol["clock"]
    prob_cfg = protocol["model"]["probabilistic"]
    scale_stop = int(clock["scaling_prefix_frames"][1])
    donor_stop = int(clock["donor_frames"][1])
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_frames"])
    n_es = int(prob_cfg["energy_draws"])
    crn_seed = int(prob_cfg["crn_seed"])

    std_by_cond = {k: e3c.standardize_condition_causal_general(v, scale_stop=scale_stop) for k, v in raw_by_cond.items()}
    st = std_by_cond[cid]
    donor_stds = [std_by_cond[k] for k in e3c.CONDITIONS if k != cid]
    pop_bundle = e3c.build_loco_donor_bundle_general(donor_stds, protocol)

    pri_ivs = (
        tuple(int(v) for v in clock["primary_spon_frames"]),
        tuple(int(v) for v in clock["primary_gap_frames"]),
        tuple(int(v) for v in clock["primary_eval_frames"]),
    )
    tail_blk = tuple(int(v) for v in clock["tail_block_frames"])
    tail_ivs = (
        tuple(int(v) for v in clock["tail_spon_rel"]),
        tuple(int(v) for v in clock["tail_gap_rel"]),
        tuple(int(v) for v in clock["tail_eval_rel"]),
    )
    st_pri = st[: int(pri_ivs[0][1]) + 1]
    st_held_pri = st_pri[:, n_anc:]
    st_tail = st[int(tail_blk[0]) : int(tail_blk[1])]
    st_held_tail = st_tail[:, n_anc:]
    prob_n_pri = _make_prob_normals(crn_seed, cond_idx, pri_ivs[0], ph, stride, n_es, n_held)
    prob_n_tail = _make_prob_normals(crn_seed + 500, cond_idx, tail_ivs[0], ph, stride, n_es, n_held)

    skey = "primary_b180_m16"
    fit = e3c.fit_causal_condition_slice_general(st, pop_bundle, cond_idx, skey, protocol, n_anc, n_held, run_c5_policy=False)
    nm = e3n.fit_prefix_noise_models(
        fit["st_pre"], fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], fit["c_held_aug"],
        fit["r_d1"], fit["r_a3_cap10"], fit_r4=False, fit_r6=False,
    )
    obs_pri = st_pri[:, :n_anc] - fit["mu_b"][:n_anc]
    obs_tail = st_tail[:, :n_anc] - fit["mu_b"][:n_anc]
    mu_h = fit["mu_h"]
    k_grid = e3c.M4_K_GRIDS[geom_key]
    task_order = fit["task_order"]
    mods = nm["models"]
    a_c2, q_c2, c_anc, c_held, r_d1 = fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], fit["c_held_aug"], float(fit["r_d1"])

    def _run_win(obs_w: np.ndarray, st_hw: np.ndarray, ivs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]], pn: dict[int, np.ndarray]) -> dict[str, Any]:
        arms_out: dict[str, dict[str, Any]] = {a: {} for a in e3c.M4_ARMS}
        for kk in k_grid:
            ks = str(kk)
            sub = np.arange(n_anc, dtype=np.int64) if kk == n_anc else np.asarray(task_order[:kk], dtype=np.int64)
            arms_out["A0"][ks] = e3n.eval_ssm_subset_e3(obs_w, st_hw, mu_h, sub, a_c2, q_c2, c_anc, mods["R0_A0"]["r_mat"], c_held, r_d1, ivs[0], ivs[1], ivs[2], ph, stride, pn, eval_prob=True)
            arms_out["A3_cap10"][ks] = e3n.eval_ssm_subset_e3(obs_w, st_hw, mu_h, sub, a_c2, q_c2, c_anc, nm["r_a3_cap10"], c_held, r_d1, ivs[0], ivs[1], ivs[2], ph, stride, pn, eval_prob=True)
            arms_out["A3_ext"][ks] = e3n.eval_ssm_subset_e3(obs_w, st_hw, mu_h, sub, a_c2, q_c2, c_anc, mods["R2_Diag_Het"]["r_mat"], c_held, r_d1, ivs[0], ivs[1], ivs[2], ph, stride, pn, eval_prob=True)
            arms_out["R3_Shrink_Corr"][ks] = e3n.eval_ssm_subset_e3(obs_w, st_hw, mu_h, sub, a_c2, q_c2, c_anc, mods["R3_Shrink_Corr"]["r_mat"], c_held, r_d1, ivs[0], ivs[1], ivs[2], ph, stride, pn, eval_prob=True)
            r5 = mods["R5_AR1_Colored"]
            arms_out["R5_AR1_Colored"][ks] = e3n.eval_augmented_ar1_subset(obs_w, st_hw, mu_h, sub, a_c2, q_c2, c_anc, c_held, r_d1, r5["phi_vec"], r5["d_v_full"], None, 0.0, ivs[0], ivs[1], ivs[2], ph, stride, pn, eval_prob=True)
            arms_out["DR1_Ridge_Prefix_Lag1"][ks] = e3r.fit_and_eval_ridge_arm("DR1_Ridge_Prefix_Lag1", fit["obs_pre"], fit["st_pre"][:, n_anc:], mu_h, donor_stds, donor_stop, sub, n_anc, obs_w, st_hw, ivs[0], ivs[1], ivs[2], stride, eval_joint_ph5=False)
            arms_out["DR3_Ridge_LOCO_Prefix_Lag1"][ks] = e3r.fit_and_eval_ridge_arm("DR3_Ridge_LOCO_Prefix_Lag1", fit["obs_pre"], fit["st_pre"][:, n_anc:], mu_h, donor_stds, donor_stop, sub, n_anc, obs_w, st_hw, ivs[0], ivs[1], ivs[2], stride, eval_joint_ph5=False)
        return arms_out

    row = {
        "geom_key": str(geom_key),
        "n_anchors": n_anc,
        "n_probes": n_held,
        "cid": str(cid),
        "condition_name": str(e3c.CONDITION_NAMES[cid]),
        "d1_meta": fit["d1_meta"],
        "cal_a3_cap10_meta": fit["cal_a3_cap10_meta"],
        "noise_cal_meta": {k: v["meta"] for k, v in nm["models"].items() if v is not None},
        "noise_min_eig": float(nm["min_eig_all"]),
        "primary": _run_win(obs_pri, st_held_pri, pri_ivs, prob_n_pri),
        "tail": _run_win(obs_tail, st_held_tail, tail_ivs, prob_n_tail),
        "elapsed_s": float(time.time() - t0),
    }
    c5m.assert_all_finite(row)
    if ckpt_path is not None:
        e3c.write_json_strict_atomic(ckpt_path, row)
    print(f"  [spatial] {geom_key}/{cid} wall={row['elapsed_s']:.1f}s sm_ext={row['noise_cal_meta']['R2_Diag_Het']['sm']}", flush=True)
    return row


def _main_worker(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any]]:
    _worker_init()
    return str(args[3]), str(args[1]), _evaluate_main_job(*args)


def _spatial_worker(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any]]:
    _worker_init()
    return str(args[3]), str(args[1]), _evaluate_spatial_job(*args)


def _causal_snapshot_e3(
    cond_idx: int, cid: str, raw_by_cond: dict[str, np.ndarray], skey: str, protocol: dict[str, Any], n_anc: int, n_held: int
) -> dict[str, Any]:
    scale_stop = int(protocol["clock"]["scaling_prefix_frames"][1])
    std_by_cond = {k: e3c.standardize_condition_causal_general(v, scale_stop=scale_stop) for k, v in raw_by_cond.items()}
    donor_stds = [std_by_cond[k] for k in e3c.CONDITIONS if k != cid]
    pop_bundle = e3c.build_loco_donor_bundle_general(donor_stds, protocol)
    fit = e3c.fit_causal_condition_slice_general(std_by_cond[cid], pop_bundle, cond_idx, skey, protocol, n_anc, n_held, run_c5_policy=True)
    nm = e3n.fit_prefix_noise_models(fit["st_pre"], fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], fit["c_held_aug"], fit["r_d1"], fit["r_a3_cap10"], fit_r4=True, fit_r6=True)
    b_len = int(fit["b"])
    obs_pre = fit["obs_pre"]
    st_held_pre = fit["st_pre"][:, n_anc:]
    donor_stop = int(protocol["clock"]["donor_frames"][1])
    w_r3, l_r3, wp_r3, _, _ = e3r._fit_ridge_h(
        obs_pre, st_held_pre - fit["mu_h"][None, :], 1, 1,
        e3r._fit_ridge_prior_w(donor_stds, donor_stop, np.arange(n_anc), n_anc, 1, 1),
    )
    dv_ext = e3r._derive_pinfo_for_backbone(fit, nm["models"]["R2_Diag_Het"]["r_mat"], cond_idx, skey, protocol)
    m_lng = e3r._eval_prefix_obs_mse_bank(
        obs_pre, dv_ext["pinfo"]["orders"], ["std_riccati", "joint_est_sync", "rotating_static", "consensus"],
        fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], nm["models"]["R2_Diag_Het"]["r_mat"], dv_ext["c0_cov"], e3c.M6_VAL_K, (20, b_len),
    )
    return {
        "r_d1": float(fit["r_d1"]),
        "r_a3_cap10": fit["r_a3_cap10"],
        "phi_hat": nm["phi_hat"],
        "noise_meta": {k: v["meta"] for k, v in nm["models"].items() if v is not None},
        "r2_mat": nm["models"]["R2_Diag_Het"]["r_mat"],
        "r3_mat": nm["models"]["R3_Shrink_Corr"]["r_mat"],
        "r4_mat": nm["models"]["R4_LowRank_Scaled"]["r_mat"],
        "r5_sig_eta": nm["models"]["R5_AR1_Colored"]["sig_eta_full"],
        "r6_sig_eta": nm["models"]["R6_AR1_ShrinkCorr"]["sig_eta_full"],
        "dr3_h1_w": w_r3,
        "dr3_h1_meta": [l_r3, wp_r3],
        "m6_ext_long_mses": m_lng,
    }


def _run_g4_causal_check(cond_idx: int, cid: str, raw_by_cond: dict[str, np.ndarray], skey: str, protocol: dict[str, Any]) -> dict[str, Any]:
    b = int(protocol["slices"][skey]["budget_frames"])
    raw_pert = {k: v.copy() for k, v in raw_by_cond.items()}
    raw_pert[cid][b:] = raw_pert[cid][b:] * 3.0
    s1 = _causal_snapshot_e3(cond_idx, cid, raw_by_cond, skey, protocol, 38, 19)
    s2 = _causal_snapshot_e3(cond_idx, cid, raw_pert, skey, protocol, 38, 19)
    cmp = c5m.recursive_compare(s1, s2, path=f"g4.{cid}.{skey}")
    return {
        "cid": cid,
        "skey": skey,
        "budget_frames": b,
        "max_abs_err": float(cmp["max_abs_err"]),
        "n_mismatches": int(cmp["n_mismatches"]),
        "bit_exact": bool(cmp["bit_exact"]),
        "mismatches": cmp["mismatches"],
    }


def _check_e1_repro(main_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    e1_res = json.loads((e3c.REPO_ROOT / "results/magi_hg/z_external_e1_zapbench_v1_results.json").read_text(encoding="utf-8"))
    max_err = 0.0
    details = {}
    for gkey, cmap in main_rows.items():
        for cid, row in cmap.items():
            for skey in e3c.SLICE_KEYS:
                e1_sl = e1_res["geometries"][gkey][cid]["slices"][skey]
                e3_sl = row["slices"][skey]
                for arm_e1, arm_e3 in (("A0", "A0"), ("A3", "A3_cap10")):
                    for kk in ("24", "38"):
                        for mk in ("online_r_real", "gap30_r_real", "spon_joint_nll"):
                            d = abs(float(e3_sl["M1"]["primary"][arm_e3][kk][mk]) - float(e1_sl["track1"]["arms"][arm_e1][kk][mk]))
                            if d > max_err:
                                max_err = d
                                details = {"gkey": gkey, "cid": cid, "skey": skey, "arm": arm_e1, "k": kk, "metric": mk, "diff": float(d)}
    return {"max_abs_err": float(max_err), "tol": 1.0e-10, "ok": bool(max_err <= 1.0e-10), "worst": details}


def _code_files_tuple() -> tuple[str, ...]:
    return (
        "experiments/magi_hg_round/z_external_e3_zapbench_common.py",
        "experiments/magi_hg_round/z_external_e3_zapbench_noise.py",
        "experiments/magi_hg_round/z_external_e3_zapbench_ridge_route.py",
        "experiments/magi_hg_round/z_external_e3_zapbench_runner.py",
        "experiments/magi_hg_round/z_external_e3_zapbench_validation.py",
        "experiments/magi_hg_round/z_external_e3_zapbench_score.py",
        "scripts/magi_hg_z_external_e3_freeze_protocol.py",
    )


def run_selftest() -> int:
    t0 = time.time()
    e3c.configure_single_thread()
    print("[selftest] verifying all upstream SHA pins...", flush=True)
    e3c.verify_all_pins()

    print("[selftest] checking 6 geometries, determinism, and shared probe labels...", flush=True)
    geom_data = e3c.load_zapbench_geometry_and_ids()
    suite1 = e3c.build_spatial_suite(geom_data)
    suite2 = e3c.build_spatial_suite(geom_data)
    assert geom_data["overlap_count"] == 0
    for gk in suite1:
        assert suite1[gk]["assignment_sha256"] == suite2[gk]["assignment_sha256"]
        if gk in ("G_km_76_19", "G_axis_grid_38_19", "G_rand_38_19"):
            assert np.array_equal(suite1[gk]["probe_labels"], suite1["primary"]["probe_labels"])
        print(f"  {gk:19s} sha={suite1[gk]['assignment_sha256'][:12]} anc={suite1[gk]['anchor_counts']['min']}/{suite1[gk]['anchor_counts']['median']}/{suite1[gk]['anchor_counts']['max']} prb={suite1[gk]['probe_counts']['min']}/{suite1[gk]['probe_counts']['median']}/{suite1[gk]['probe_counts']['max']}", flush=True)

    print("[selftest] running exact math oracles...", flush=True)
    orc = e3n.run_e3_math_oracles()
    print("  oracles:", json.dumps(orc), flush=True)
    assert orc["all_ok"] is True

    proto = e3c.build_protocol_dict(_code_files_tuple())
    raw_pri = e3c.load_parceled_conditions_general(e3c.CACHE_DIR, suite1["primary"])
    print("[selftest] checking G4 causal prefix invariance on 00/primary_b180_m16...", flush=True)
    g4 = _run_g4_causal_check(0, "00", raw_pri, "primary_b180_m16", proto)
    print(f"  G4 00/primary_b180_m16: max_abs_err={g4['max_abs_err']} bit_exact={g4['bit_exact']}", flush=True)
    if not g4["bit_exact"]:
        print("  mismatch:", g4["mismatches"][:3], flush=True)
        return 1
    print(f"[selftest] PASS in {time.time() - t0:.1f}s", flush=True)
    return 0


def run_smoke() -> int:
    t0 = time.time()
    e3c.configure_single_thread()
    proto = e3c.build_protocol_dict(_code_files_tuple())
    geom_data = e3c.load_zapbench_geometry_and_ids()
    suite = e3c.build_spatial_suite(geom_data)
    raw_pri = e3c.load_parceled_conditions_general(e3c.CACHE_DIR, suite["primary"])

    print("[smoke] running primary 00 & 08 in parallel (workers=2)...", flush=True)
    ctx = mp.get_context("spawn")
    t_m = time.time()
    par_rows: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx, initializer=_worker_init) as ex:
        for gk, cid, row in ex.map(_main_worker, [
            (0, "00", raw_pri, "primary", suite["primary"], proto, None),
            (7, "08", raw_pri, "primary", suite["primary"], proto, None),
        ]):
            par_rows[cid] = row
    m_wall = time.time() - t_m

    rep = _check_e1_repro({"primary": par_rows})
    print(f"[smoke] E1 repro: ok={rep['ok']} max_abs_err={rep['max_abs_err']:.3e} worst={rep['worst']}", flush=True)
    if not rep["ok"]:
        return 1

    seq_00 = _evaluate_main_job(0, "00", raw_pri, "primary", suite["primary"], proto, None)
    g5 = c5m.recursive_compare(par_rows["00"], seq_00, path="g5.00", skip_keys=("elapsed_s", "fit_s", "total_slice_s", "timing"))
    print(f"[smoke] G5 seq-vs-par 00: max_abs_err={g5['max_abs_err']} bit_exact={g5['bit_exact']}", flush=True)
    if not g5["bit_exact"]:
        return 1

    print("[smoke] running condition 00 on all 4 new spatial geometries...", flush=True)
    t_sp = time.time()
    sp_times = {}
    for gk in e3c.M4_NEW_GEOMS:
        raw_g = e3c.load_parceled_conditions_general(e3c.CACHE_DIR, suite[gk])
        r = _evaluate_spatial_job(0, "00", raw_g, gk, suite[gk], proto, None)
        sp_times[gk] = r["elapsed_s"]
    sp_wall = time.time() - t_sp
    proj_main_min = (max(r["elapsed_s"] for r in par_rows.values()) * 16.0 / 4.0) / 60.0
    proj_sp_min = (sum(sp_times.values()) * 8.0 / 4.0) / 60.0
    print(f"[smoke] PASS total={time.time() - t0:.1f}s | proj_main≈{proj_main_min:.1f}m | proj_spatial≈{proj_sp_min:.1f}m | sp_times={sp_times}", flush=True)
    return 0


def run_part(part: str) -> int:
    t0 = time.time()
    e3c.configure_single_thread()
    pctx = e3c.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")
    proto = pctx["protocol"]
    geom_data = e3c.load_zapbench_geometry_and_ids()
    suite = e3c.build_spatial_suite(geom_data)
    ckpt_dir = e3c.SCRATCH_DIR / part
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    if part == "main_38_19":
        raw_map = {gk: e3c.load_parceled_conditions_general(e3c.CACHE_DIR, suite[gk]) for gk in e3c.GEOMETRY_ORDER}
        tasks = [
            (ci, cid, raw_map[gk], gk, suite[gk], proto, ckpt_dir / f"{gk}__{cid}.json")
            for gk in e3c.GEOMETRY_ORDER
            for ci, cid in enumerate(e3c.CONDITIONS)
        ]
        print(f"[part:main_38_19] running {len(tasks)} jobs on {e3c.N_WORKERS} spawn workers...", flush=True)
        rows: dict[str, dict[str, Any]] = {gk: {} for gk in e3c.GEOMETRY_ORDER}
        with ProcessPoolExecutor(max_workers=e3c.N_WORKERS, mp_context=ctx, initializer=_worker_init) as ex:
            for gk, cid, out in ex.map(_main_worker, tasks):
                rows[gk][cid] = out
        for gk in e3c.GEOMETRY_ORDER:
            rows[gk] = {cid: rows[gk][cid] for cid in e3c.CONDITIONS}
        g4_checks = [
            _run_g4_causal_check(e3c.CONDITIONS.index(cid), cid, raw_map["primary"], skey, proto)
            for cid in ("00", "08")
            for skey in e3c.SLICE_KEYS
        ]
        g5_checks = []
        for cid in ("00", "08"):
            seq_r = _evaluate_main_job(e3c.CONDITIONS.index(cid), cid, raw_map["primary"], "primary", suite["primary"], proto, None)
            cmp = c5m.recursive_compare(rows["primary"][cid], seq_r, path=f"g5.{cid}", skip_keys=("elapsed_s", "fit_s", "total_slice_s", "timing"))
            g5_checks.append({"cid": cid, "max_abs_err": float(cmp["max_abs_err"]), "bit_exact": bool(cmp["bit_exact"]), "n_mismatches": int(cmp["n_mismatches"])})
        payload = {
            "part": part,
            "protocol_body_sha256": pctx["protocol_body_sha256"],
            "geometries": rows,
            "g4_causal_perturbation": g4_checks,
            "g5_context_invariance": g5_checks,
            "wall_seconds": float(time.time() - t0),
        }
    elif part == "spatial_scale":
        raw_map = {gk: e3c.load_parceled_conditions_general(e3c.CACHE_DIR, suite[gk]) for gk in e3c.M4_NEW_GEOMS}
        tasks = [
            (ci, cid, raw_map[gk], gk, suite[gk], proto, ckpt_dir / f"{gk}__{cid}.json")
            for gk in e3c.M4_NEW_GEOMS
            for ci, cid in enumerate(e3c.CONDITIONS)
        ]
        print(f"[part:spatial_scale] running {len(tasks)} jobs on {e3c.N_WORKERS} spawn workers...", flush=True)
        rows_sp: dict[str, dict[str, Any]] = {gk: {} for gk in e3c.M4_NEW_GEOMS}
        with ProcessPoolExecutor(max_workers=e3c.N_WORKERS, mp_context=ctx, initializer=_worker_init) as ex:
            for gk, cid, out in ex.map(_spatial_worker, tasks):
                rows_sp[gk][cid] = out
        for gk in e3c.M4_NEW_GEOMS:
            rows_sp[gk] = {cid: rows_sp[gk][cid] for cid in e3c.CONDITIONS}
        payload = {
            "part": part,
            "protocol_body_sha256": pctx["protocol_body_sha256"],
            "spatial_geometries": rows_sp,
            "wall_seconds": float(time.time() - t0),
        }
    else:
        raise ValueError(f"Unknown part: {part}")

    out_path = e3c.SCRATCH_DIR / f"{part}.json"
    e3c.write_json_strict_atomic(out_path, payload)
    print(f"[part:{part}] DONE wall={payload['wall_seconds']:.1f}s -> {out_path}", flush=True)
    return 0


def run_assemble() -> int:
    e3c.configure_single_thread()
    pctx = e3c.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")
    p_main = json.loads((e3c.SCRATCH_DIR / "main_38_19.json").read_text(encoding="utf-8"))
    p_sp = json.loads((e3c.SCRATCH_DIR / "spatial_scale.json").read_text(encoding="utf-8"))
    for nm, pd in (("main_38_19", p_main), ("spatial_scale", p_sp)):
        if pd.get("protocol_body_sha256") != pctx["protocol_body_sha256"]:
            raise ValueError(f"Part {nm} protocol_body_sha256 mismatch")

    geom_data = e3c.load_zapbench_geometry_and_ids()
    suite = e3c.build_spatial_suite(geom_data)
    oracles = e3n.run_e3_math_oracles()
    e1_repro = _check_e1_repro(p_main["geometries"])
    total_wall = float(p_main["wall_seconds"]) + float(p_sp["wall_seconds"])

    results: dict[str, Any] = {
        "schema": e3c.SCHEMA_RESULTS,
        "lane": pctx["protocol"]["lane"],
        "baseline_commit": e3c.BASELINE_COMMIT,
        "created_utc": e3c.utc_now_iso(),
        **e3c.GOVERNANCE_FLAGS,
        "protocol_sha256": pctx["protocol_sha256"],
        "protocol_body_sha256": pctx["protocol_body_sha256"],
        "n_workers": e3c.N_WORKERS,
        "part_wall_seconds": {"main_38_19": float(p_main["wall_seconds"]), "spatial_scale": float(p_sp["wall_seconds"])},
        "total_wall_seconds": total_wall,
        "geometry_meta": {
            "overlap_count": int(geom_data["overlap_count"]),
            "parcellations": {gk: e3c.parcellation_meta(suite[gk]) for gk in suite},
        },
        "checks": {
            "math_oracles": oracles,
            "e1_repro": e1_repro,
            "g4_causal_perturbation": p_main["g4_causal_perturbation"],
            "g5_context_invariance": p_main["g5_context_invariance"],
        },
        "geometries": p_main["geometries"],
        "spatial_geometries": p_sp["spatial_geometries"],
        "all_finite": True,
    }
    c5m.assert_all_finite(results)
    sha = e3c.write_json_strict_atomic(e3c.RESULTS_PATH, results)
    print(f"[assemble] wrote {e3c.RESULTS_PATH} sha256={sha} wall={total_wall:.1f}s e1_repro={e1_repro['ok']}({e1_repro['max_abs_err']:.2e})", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--selftest", action="store_true")
    grp.add_argument("--smoke", action="store_true")
    grp.add_argument("--part", choices=("main_38_19", "spatial_scale"))
    grp.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    if args.smoke:
        return run_smoke()
    if args.part:
        return run_part(args.part)
    return run_assemble()


if __name__ == "__main__":
    raise SystemExit(main())
