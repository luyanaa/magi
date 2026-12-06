"""D7.1 & D7.2: Multi-Animal Equivariant Alignment and Hierarchical Shared Dynamics on Toyoshima (24 Recordings / 21 Unique Animals).

Firewall & Provenance Boundaries:
  * Uses ONLY the 24 verified Toyoshima recordings (21 unique animal_id values,
    including repeat-measurement animals 15, 17, 23) from `data_ladder/c_elegans_salt`.
  * Strict Leave-One-Animal-Out (LOAO): when testing any recording with animal_id == a,
    ALL recordings with animal_id == a are excluded from MultiAnimalChartAtlas and
    SharedMacroDynamicsPrior.
  * Never touches HF_* or RawRandi cohorts, and never imports `batch3_data`.
  * Non-interventional cross-animal transfer only (`C23 HOLD` maintained; upstream
    `cleandata_smoothened2` smoothing caveat documented).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AutonomousRealizationGenerator,
    CausalHuberDecomposer,
    CausalPCAChart,
    MultiAnimalChartAtlas,
    SharedMacroDynamicsPrior,
    StochasticPersistenceBaseline,
    align_loadings_procrustes,
    canonical_neuron_label,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
from decoder.multi_animal import _scale_loadings, _unique_label_positions  # noqa: E402
import d5_1_2_baselines_and_calibration as d512  # noqa: E402
from d5_path_scoring import sampled_origin_scores  # noqa: E402
import h6_core  # noqa: E402
import h6_late_path_replication_card as h6_late  # noqa: E402

SALT_ROOT = (REPO_ROOT.parent / "data_ladder" / "c_elegans_salt").resolve()
DEFAULT_OUT_PATH = ROUND_DIR / "d7_1_2_toyoshima_transfer_results.json"
REGIMES = ("10H", "20H", "30H", "full")


def _load_toyoshima_all_24() -> list[dict[str, Any]]:
    manifest_rows = h6_late.load_manifest_records()
    b1_proto = h6_core.strict_json_load(
        h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
    )
    recs: list[dict[str, Any]] = []
    for sid, mrow in sorted(manifest_rows.items(), key=lambda kv: int(kv[0])):
        rec = h6_late.load_verified_record(str(sid), mrow, b1_proto)
        id_path = SALT_ROOT / "calcium_ids" / f"{sid}.txt"
        labels = id_path.read_text(encoding="utf-8").splitlines() if id_path.is_file() else []
        rate = float(rec["rate_hz"])
        H = max(4, int(round(5.0 * rate)))  # unified ~5.0 s physical macro step
        rec["H_step"] = H
        rec["cycle_frames"] = max(H, int(round(2.0 * float(rec["half_period"]))))
        rec["animal_id"] = str(mrow["animal"]).strip()
        rec["labels"] = labels

        nc = int(rec["n_cycles"])
        edges = np.asarray(rec["edges"], dtype=np.int64)
        T = int(rec["frames"])
        if nc >= 13:
            fs, fe = int(edges[0]), int(edges[10])
            cs, ce = int(edges[10]), int(edges[12])
            ts, te = int(edges[12]), int(edges[nc])
        else:
            n_b = T // H
            n_fit_b = max(30, int(round(0.50 * n_b)))
            n_cal_b = max(14, int(round(0.20 * n_b)))
            fs, fe = 0, n_fit_b * H
            cs, ce = fe, fe + n_cal_b * H
            ts, te = ce, T
        rec["full_split"] = (fs, fe, cs, ce, ts, te)
        recs.append(rec)

    uniq_animals = {r["animal_id"] for r in recs}
    if len(recs) != 24 or len(uniq_animals) != 21:
        raise RuntimeError(f"Expected 24 Toyoshima recordings / 21 unique animals, got {len(recs)} / {len(uniq_animals)}")
    return recs


def _prepare_regime_view(rec: Mapping[str, Any], regime: str) -> dict[str, Any]:
    y = np.asarray(rec["y"], dtype=np.float64)
    H = int(rec["H_step"])
    dt = 1.0 / float(rec["rate_hz"])
    cyc = int(rec["cycle_frames"])
    fs_full, fe_full, cs_full, ce_full, ts_full, te_full = rec["full_split"]
    if regime == "full":
        fs, fe, cs, ce, ts, te = fs_full, fe_full, cs_full, ce_full, ts_full, te_full
    else:
        nf = int(regime.rstrip("H"))
        nc = 14
        ts, te = ts_full, te_full
        ce = ts
        fe = ce - nc * H
        cs = fe
        fs = fe - nf * H
        if fs < 0:
            raise RuntimeError(f"Recording {rec['record_id']} insufficient frames for {regime}")

    chart = CausalPCAChart(dim=3).fit(y[fs:fe])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    eff_cyc = min(cyc, max((fe - fs) // 3, H))
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[fs:fe], cycle_frames=eff_cyc)
    s, o = huber.transform(x)
    return {
        "y_std": y_std, "x": x, "s": s, "o": o, "chart": chart,
        "dt": dt, "H": H,
        "fs": fs, "fe": fe, "cs": cs, "ce": ce, "ts": ts, "te": te,
    }


def _eval_gen_w46(
    gen: AutonomousRealizationGenerator,
    p: Mapping[str, Any],
    origins: np.ndarray,
    seed: int,
    mc_draws: int = 32,
) -> dict[str, float]:
    H, C = int(p["H"]), p["y_std"].shape[1]
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][int(u) + w46_offsets] for u in origins], axis=0)
    y_w46_true = y_chunks.reshape(-1, C)
    x_chunks = np.stack([p["x"][int(u) + w46_offsets] for u in origins], axis=0)

    st_list = [gen.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    bat, _ = gen.rollout_simulate(
        d512._stack_states(st_list, mc_draws), 6, num_samples=mc_draws * origins.size,
        rng=np.random.default_rng(seed), stochastic=True, substep_bridge=True,
    )
    bat = bat.reshape(mc_draws, origins.size, 6 * H, C)
    w46_chunks = np.transpose(bat[:, :, w46_local, :], (1, 0, 2, 3))
    cat = bat[:, :, w46_local, :].reshape(mc_draws, -1, C)

    x_samps = p["chart"].project_std(cat.reshape(-1, C)).reshape(mc_draws, origins.size, 3, 3)
    x_mu = np.mean(x_samps, axis=0)
    macro_mse = float(np.mean((x_mu - x_chunks) ** 2))

    es = _norm_es(cat, y_w46_true)
    f_rows = list(sampled_origin_scores(
        bat, p["y_std"], origins, lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10)
    ))
    stdr = float(d512._avg_rows(f_rows)["std_ratio"])
    cal = evaluate_path_calibration(cat, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks)
    return {
        "macro_mse": macro_mse,
        "es_norm": es,
        "std_ratio": stdr,
        "joint_9d_cov90": float(cal["joint_9d_cov90"]),
        "vs_05": float(cal["vs_05"]),
    }


def _eval_persist_w46(
    yf: np.ndarray,
    yc: np.ndarray,
    p: Mapping[str, Any],
    origins: np.ndarray,
    seed: int,
    mc_draws: int = 32,
) -> dict[str, float]:
    H, C = int(p["H"]), p["y_std"].shape[1]
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][int(u) + w46_offsets] for u in origins], axis=0)
    y_w46_true = y_chunks.reshape(-1, C)
    x_chunks = np.stack([p["x"][int(u) + w46_offsets] for u in origins], axis=0)

    mp = StochasticPersistenceBaseline().fit(yf, yc, step_frames=H, seed=seed)
    bat = np.empty((mc_draws, origins.size, 6 * H, C), dtype=np.float64)
    for oi, u in enumerate(origins):
        y0_rep = np.repeat(p["y_std"][int(u)][None, :], mc_draws, axis=0)
        bat[:, oi] = mp.rollout_simulate(y0_rep, 6 * H, rng=np.random.default_rng(seed + oi))
    w46_chunks = np.transpose(bat[:, :, w46_local, :], (1, 0, 2, 3))
    cat = bat[:, :, w46_local, :].reshape(mc_draws, -1, C)

    x_samps = p["chart"].project_std(cat.reshape(-1, C)).reshape(mc_draws, origins.size, 3, 3)
    macro_mse = float(np.mean((np.mean(x_samps, axis=0) - x_chunks) ** 2))
    es = _norm_es(cat, y_w46_true)
    f_rows = list(sampled_origin_scores(
        bat, p["y_std"], origins, lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10)
    ))
    stdr = float(d512._avg_rows(f_rows)["std_ratio"])
    cal = evaluate_path_calibration(cat, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks)
    return {
        "macro_mse": macro_mse,
        "es_norm": es,
        "std_ratio": stdr,
        "joint_9d_cov90": float(cal["joint_9d_cov90"]),
        "vs_05": float(cal["vs_05"]),
    }


def _pairwise_alignment_stats(full_views: Sequence[dict[str, Any]]) -> dict[str, float]:
    within_cos, cross_cos = [], []
    within_frob, cross_frob = [], []
    n = len(full_views)
    for i in range(n):
        Vi = _scale_loadings(full_views[i]["p"]["chart"].components_)
        mi = _unique_label_positions(full_views[i]["rec"]["labels"])
        ai = full_views[i]["rec"]["animal_id"]
        for j in range(i + 1, n):
            Vj = _scale_loadings(full_views[j]["p"]["chart"].components_)
            mj = _unique_label_positions(full_views[j]["rec"]["labels"])
            aj = full_views[j]["rec"]["animal_id"]
            shared = sorted(lbl for lbl in mi if lbl in mj)
            if len(shared) < 3:
                continue
            Va = np.stack([Vi[mi[lbl]] for lbl in shared], axis=0)
            Vb = np.stack([Vj[mj[lbl]] for lbl in shared], axis=0)
            _, cos, rf = align_loadings_procrustes(Va, Vb)
            if ai == aj:
                within_cos.append(cos)
                within_frob.append(rf)
            else:
                cross_cos.append(cos)
                cross_frob.append(rf)
    return {
        "n_within_pairs": len(within_cos),
        "n_cross_pairs": len(cross_cos),
        "within_animal_cos": float(np.mean(within_cos)),
        "cross_animal_cos": float(np.mean(cross_cos)),
        "within_animal_rel_frob": float(np.mean(within_frob)),
        "cross_animal_rel_frob": float(np.mean(cross_frob)),
    }


def _aggregate_by_unique_animals(rows: Sequence[Mapping[str, Any]], arms: Sequence[str], metrics: Sequence[str]) -> dict[str, dict[str, float]]:
    """Equal weight per unique animal (averaging multiple recordings of animals 15/17/23)."""
    by_anim: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_anim.setdefault(str(r["animal_id"]), []).append(r)

    out: dict[str, dict[str, float]] = {}
    for arm in arms:
        arm_vals: dict[str, float] = {}
        for mk in metrics:
            per_a = [float(np.mean([r["arms"][arm][mk] for r in arecs])) for arecs in by_anim.values()]
            arm_vals[mk] = float(np.mean(per_a))
        out[arm] = arm_vals
    return out


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    recs = _load_toyoshima_all_24()
    full_views = [{"rec": r, "p": _prepare_regime_view(r, "full")} for r in recs]

    # Pairwise within-animal vs cross-animal Procrustes alignment audit (D7.2)
    pairwise_stats = _pairwise_alignment_stats(full_views)

    # Empirical O(3) equivariance verification on a held-out real chart
    fv0 = full_views[0]
    other_full = [fv for fv in full_views if fv["rec"]["animal_id"] != fv0["rec"]["animal_id"]]
    atlas_eq = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
        {"V": fv["p"]["chart"].components_, "labels": fv["rec"]["labels"]} for fv in other_full
    ])
    V_test = fv0["p"]["chart"].components_
    Q_rand, _ = np.linalg.qr(np.random.default_rng(seed + 707).standard_normal((3, 3)))
    al0 = atlas_eq.align_animal(V_test, fv0["rec"]["labels"], mode="label_procrustes")
    alQ = atlas_eq.align_animal(V_test @ Q_rand, fv0["rec"]["labels"], mode="label_procrustes")
    p0 = fv0["p"]
    z0 = atlas_eq.rotate_macro_sequence(p0["x"], al0["R"])
    zQ = atlas_eq.rotate_macro_sequence(p0["x"] @ Q_rand, alQ["R"])
    equiv_max_diff = float(np.max(np.abs(z0 - zQ)))

    # Strict LOAO cross-animal Transfer across REGIMES = ("10H", "20H", "30H", "full")
    d72_align_rows: list[dict[str, Any]] = []
    regime_rows: dict[str, list[dict[str, Any]]] = {rg: [] for rg in REGIMES}
    repeat_animal_rows: list[dict[str, Any]] = []

    # Cache full-prefix local views for LOAO prior training (each training animal contributes full fit!)
    for idx_target, fv in enumerate(full_views):
        rec_t = fv["rec"]
        aid = rec_t["animal_id"]
        sid = str(rec_t["record_id"])
        H = int(rec_t["H_step"])
        train_fvs = [ov for ov in full_views if ov["rec"]["animal_id"] != aid]

        # Build LOAO MultiAnimalChartAtlas from other 20 animals' full causal fit charts
        atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
            {"V": ov["p"]["chart"].components_, "labels": ov["rec"]["labels"]} for ov in train_fvs
        ])
        aligned_train = []
        for ov in train_fvs:
            ovp = ov["p"]
            al_tr = atlas.align_animal(ovp["chart"].components_, ov["rec"]["labels"], mode="label_procrustes")
            R_tr = al_tr["R"]
            fs_o, fe_o = ovp["fs"], ovp["fe"]
            aligned_train.append({
                "animal_id": ov["rec"]["animal_id"],
                "z_x_fit": atlas.rotate_macro_sequence(ovp["x"][fs_o:fe_o], R_tr),
                "z_s_fit": atlas.rotate_macro_sequence(ovp["s"][fs_o:fe_o], R_tr),
                "z_o_fit": atlas.rotate_macro_sequence(ovp["o"][fs_o:fe_o], R_tr),
            })
        prior_loao = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_train, step_frames=H)

        for rg in REGIMES:
            p = fv["p"] if rg == "full" else _prepare_regime_view(rec_t, rg)
            fs, fe, cs, ce, ts, te = p["fs"], p["fe"], p["cs"], p["ce"], p["ts"], p["te"]
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            cands = np.arange(max(ts, fs + H), te - 6 * H, H, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 6.0))) if cands.size else 1
            origins = cands[::stride][:6]
            rec_seed = seed + idx_target * 17 + len(rg)

            # Align target animal's causal fit chart to LOAO atlas
            al_proc = atlas.align_animal(p["chart"].components_, rec_t["labels"], mode="label_procrustes")
            al_id = atlas.align_animal(p["chart"].components_, rec_t["labels"], mode="identity")
            al_shuf = atlas.align_animal(p["chart"].components_, rec_t["labels"], mode="shuffled", seed=rec_seed)
            al_free = atlas.align_animal(p["chart"].components_, rec_t["labels"], mode="label_free_dyn", x_fit=p["x"][fs:fe])
            if rg == "full":
                d72_align_rows.append({
                    "record_id": sid, "animal_id": aid,
                    "n_shared": al_proc["n_shared_labels"],
                    "label_procrustes": {"cos": al_proc["cosine_sim"], "frob": al_proc["rel_frob_error"]},
                    "identity": {"cos": al_id["cosine_sim"], "frob": al_id["rel_frob_error"]},
                    "shuffled": {"cos": al_shuf["cosine_sim"], "frob": al_shuf["rel_frob_error"]},
                    "label_free_dyn": {"cos": al_free["cosine_sim"], "frob": al_free["rel_frob_error"]},
                })

            # Fit local anchor + stateful decoder once per (record, regime), then evaluate each macro arm
            gen_loc = AutonomousRealizationGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=p["dt"], step_frames=H, seed=rec_seed,
            )

            arms_res: dict[str, Any] = {}
            arms_res["Low_StochPersist"] = _eval_persist_w46(yf, yc, p, origins, seed=rec_seed + 1)
            arms_res["LocalOnly_SingleAnimal"] = _eval_gen_w46(gen_loc, p, origins, seed=rec_seed + 2)

            mac_zs = prior_loao.build_hierarchical_macro(
                p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                al_proc["R"], step_frames=H, mode="zero_shot", seed=rec_seed + 3,
            )
            gen_zs = copy.deepcopy(gen_loc)
            gen_zs.macro = mac_zs
            arms_res["ZeroShot_Shared_Aligned"] = _eval_gen_w46(gen_zs, p, origins, seed=rec_seed + 3)

            mac_hi = prior_loao.build_hierarchical_macro(
                p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                al_proc["R"], step_frames=H, mode="hierarchical", seed=rec_seed + 4,
            )
            gen_hi = copy.deepcopy(gen_loc)
            gen_hi.macro = mac_hi
            arms_res["Hierarchical_SharedPlusDelta"] = _eval_gen_w46(gen_hi, p, origins, seed=rec_seed + 4)

            if rg == "full":
                # Also test ZeroShot under Unaligned (R=I) and Shuffled controls for D7.2
                for cname, al_c in (("ZeroShot_Shared_Unaligned", al_id), ("ZeroShot_Shared_Shuffled", al_shuf)):
                    mac_c = prior_loao.build_hierarchical_macro(
                        p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                        p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                        al_c["R"], step_frames=H, mode="zero_shot", seed=rec_seed + 5,
                    )
                    gen_c = copy.deepcopy(gen_loc)
                    gen_c.macro = mac_c
                    arms_res[cname] = _eval_gen_w46(gen_c, p, origins, seed=rec_seed + 5)

                # Same-animal cross-session transfer upper-bound check on repeat animals 15, 17, 23
                same_others = [ov for ov in full_views if ov["rec"]["animal_id"] == aid and str(ov["rec"]["record_id"]) != sid]
                if same_others:
                    ov_s = same_others[0]
                    ovp = ov_s["p"]
                    at_same = MultiAnimalChartAtlas(dim=3, n_gpa_iters=4).fit([
                        {"V": ovp["chart"].components_, "labels": ov_s["rec"]["labels"]}
                    ])
                    al_same = at_same.align_animal(p["chart"].components_, rec_t["labels"], mode="label_procrustes")
                    pr_same = SharedMacroDynamicsPrior().fit_from_aligned_trajectories([
                        {
                            "animal_id": f"same_{aid}",
                            "z_x_fit": ovp["x"][ovp["fs"]:ovp["fe"]],
                            "z_s_fit": ovp["s"][ovp["fs"]:ovp["fe"]],
                            "z_o_fit": ovp["o"][ovp["fs"]:ovp["fe"]],
                        }
                    ], step_frames=H)
                    mac_same = pr_same.build_hierarchical_macro(
                        p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                        p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                        al_same["R"], step_frames=H, mode="zero_shot", seed=rec_seed + 6,
                    )
                    gen_same = copy.deepcopy(gen_loc)
                    gen_same.macro = mac_same
                    ev_same = _eval_gen_w46(gen_same, p, origins, seed=rec_seed + 6)
                    repeat_animal_rows.append({
                        "record_id": sid, "source_record_id": str(ov_s["rec"]["record_id"]), "animal_id": aid,
                        "align_cos": al_same["cosine_sim"],
                        "SameAnimal_RepeatTransfer": ev_same,
                        "CrossAnimal_ZeroShot": arms_res["ZeroShot_Shared_Aligned"],
                        "LocalOnly_SingleAnimal": arms_res["LocalOnly_SingleAnimal"],
                    })

            regime_rows[rg].append({"record_id": sid, "animal_id": aid, "arms": arms_res})

        if (idx_target + 1) % 6 == 0 or idx_target + 1 == len(full_views):
            r10 = regime_rows["10H"][-1]["arms"]
            rfull = regime_rows["full"][-1]["arms"]
            print(
                f"[D7] {idx_target+1:2d}/24 sid={sid:2s} anim={aid:2s} cos={d72_align_rows[-1]['label_procrustes']['cos']:.3f} | "
                f"10H ES Loc={r10['LocalOnly_SingleAnimal']['es_norm']:.3f}->Hier={r10['Hierarchical_SharedPlusDelta']['es_norm']:.3f} | "
                f"Full ES Loc={rfull['LocalOnly_SingleAnimal']['es_norm']:.3f}->Hier={rfull['Hierarchical_SharedPlusDelta']['es_norm']:.3f}",
                flush=True,
            )

    metrics = ("macro_mse", "es_norm", "std_ratio", "joint_9d_cov90", "vs_05")
    base_arms = ("Low_StochPersist", "LocalOnly_SingleAnimal", "ZeroShot_Shared_Aligned", "Hierarchical_SharedPlusDelta")
    d71_summary = {}
    for rg in REGIMES:
        arms_rg = base_arms + (("ZeroShot_Shared_Unaligned", "ZeroShot_Shared_Shuffled") if rg == "full" else ())
        d71_summary[rg] = _aggregate_by_unique_animals(regime_rows[rg], arms_rg, metrics)

    d72_align_summary = {
        m: {
            "cos": float(np.mean([r[m]["cos"] for r in d72_align_rows])),
            "rel_frob": float(np.mean([r[m]["frob"] for r in d72_align_rows])),
        }
        for m in ("label_procrustes", "identity", "shuffled", "label_free_dyn")
    }
    repeat_summary = {
        "n_directed_pairs": len(repeat_animal_rows),
        "mean_align_cos": float(np.mean([r["align_cos"] for r in repeat_animal_rows])),
        "SameAnimal_RepeatTransfer": {mk: float(np.mean([r["SameAnimal_RepeatTransfer"][mk] for r in repeat_animal_rows])) for mk in metrics},
        "CrossAnimal_ZeroShot": {mk: float(np.mean([r["CrossAnimal_ZeroShot"][mk] for r in repeat_animal_rows])) for mk in metrics},
        "LocalOnly_SingleAnimal": {mk: float(np.mean([r["LocalOnly_SingleAnimal"][mk] for r in repeat_animal_rows])) for mk in metrics},
    }

    s10 = d71_summary["10H"]
    s20 = d71_summary["20H"]
    sf = d71_summary["full"]

    gates = {
        # D7.2 gates
        "procrustes_beats_identity_and_shuffled_cos": bool(
            d72_align_summary["label_procrustes"]["cos"] > d72_align_summary["identity"]["cos"]
            and d72_align_summary["label_procrustes"]["cos"] > d72_align_summary["shuffled"]["cos"]
            and d72_align_summary["label_procrustes"]["rel_frob"] < d72_align_summary["identity"]["rel_frob"]
            and d72_align_summary["label_procrustes"]["rel_frob"] < d72_align_summary["shuffled"]["rel_frob"]
        ),
        "within_animal_repeat_exceeds_cross_animal_cos": bool(
            pairwise_stats["within_animal_cos"] > pairwise_stats["cross_animal_cos"]
        ),
        "aligned_zeroshot_beats_unaligned_and_shuffled_mse": bool(
            sf["ZeroShot_Shared_Aligned"]["macro_mse"] < sf["ZeroShot_Shared_Unaligned"]["macro_mse"]
            and sf["ZeroShot_Shared_Aligned"]["macro_mse"] < sf["ZeroShot_Shared_Shuffled"]["macro_mse"]
        ),
        "exact_od_equivariance_holds_empirically": bool(equiv_max_diff < 1e-10),
        # D7.1 gates
        "short_prefix_hierarchical_beats_local_only_es_and_mse": bool(
            s10["Hierarchical_SharedPlusDelta"]["es_norm"] < s10["LocalOnly_SingleAnimal"]["es_norm"]
            and s10["Hierarchical_SharedPlusDelta"]["macro_mse"] < s10["LocalOnly_SingleAnimal"]["macro_mse"]
            and s20["Hierarchical_SharedPlusDelta"]["es_norm"] < s20["LocalOnly_SingleAnimal"]["es_norm"]
            and s20["Hierarchical_SharedPlusDelta"]["macro_mse"] < s20["LocalOnly_SingleAnimal"]["macro_mse"]
        ),
        "short_prefix_hierarchical_stabilizes_j9d_and_stdr": bool(
            s10["Hierarchical_SharedPlusDelta"]["joint_9d_cov90"] > s10["Low_StochPersist"]["joint_9d_cov90"]
            and abs(s10["Hierarchical_SharedPlusDelta"]["std_ratio"] - 1.0) <= abs(s10["LocalOnly_SingleAnimal"]["std_ratio"] - 1.0) + 1e-4
        ),
        "full_prefix_hierarchical_noninferior_local": bool(
            sf["Hierarchical_SharedPlusDelta"]["es_norm"] <= 1.005 * sf["LocalOnly_SingleAnimal"]["es_norm"]
            and sf["Hierarchical_SharedPlusDelta"]["vs_05"] <= 1.005 * sf["LocalOnly_SingleAnimal"]["vs_05"]
        ),
        "repeat_animal_upper_bound_valid": bool(
            repeat_summary["n_directed_pairs"] == 6
            and repeat_summary["SameAnimal_RepeatTransfer"]["macro_mse"] <= 2.0 * repeat_summary["LocalOnly_SingleAnimal"]["macro_mse"]
        ),
    }

    payload = {
        "schema": "magi_d.d7_1_2_toyoshima_transfer.v1",
        "firewall": "strict_toyoshima_24rec_21animals_LOAO",
        "elapsed_s": float(time.perf_counter() - t0),
        "n_recordings": len(recs),
        "n_unique_animals": 21,
        "od_equivariance_max_diff": equiv_max_diff,
        "pairwise_alignment": pairwise_stats,
        "d72_loao_alignment": d72_align_summary,
        "d71_animal_averaged_by_regime": d71_summary,
        "repeat_animal_upper_bound": repeat_summary,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D7.1/D7.2 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
