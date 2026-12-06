"""D7.3: Salt-Phase Confounding Ablation, 21-Animal Paired Bootstrap CIs, & Label Robustness on Toyoshima.

Firewall Guarantee:
  Uses ONLY the 24 verified Toyoshima recordings / 21 unique animals from
  `data_ladder/c_elegans_salt` under strict Leave-One-Animal-Out (LOAO).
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
    MultiAnimalChartAtlas,
    SharedMacroDynamicsPrior,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
from decoder.multi_animal import canonical_neuron_label  # noqa: E402
import d7_1_2_toyoshima_transfer as d712  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d7_3_alignment_ablation_results.json"
REGIMES = ("10H", "20H", "30H", "full")


def _salt_harmonic_design(n_frames: int, first_frame: float, half_period: float, n_harm: int = 4) -> np.ndarray:
    t = np.arange(int(n_frames), dtype=np.float64)
    phase = 2.0 * np.pi * (t - float(first_frame)) / max(2.0 * float(half_period), 1.0)
    cols = [np.ones(int(n_frames), dtype=np.float64)]
    for m in range(1, n_harm + 1):
        cols.append(np.sin(float(m) * phase))
        cols.append(np.cos(float(m) * phase))
    return np.column_stack(cols)


def _fit_causal_salt_regressor(
    x_full: np.ndarray,
    first_frame: float,
    half_period: float,
    fs: int,
    fe: int,
    cs: int,
    ce: int,
) -> np.ndarray:
    S = _salt_harmonic_design(x_full.shape[0], first_frame, half_period, n_harm=4)
    Sf, Yf = S[fs:fe], x_full[fs:fe]
    Sc, Yc = S[cs:ce], x_full[cs:ce]
    p = Sf.shape[1]
    eye_p = np.eye(p, dtype=np.float64)
    eye_p[0, 0] = 0.0
    best_mse = float("inf")
    best_W = np.zeros((p, x_full.shape[1]), dtype=np.float64)
    for ridge in (0.1, 1.0, 10.0, 100.0, 1000.0):
        W = np.linalg.solve(Sf.T @ Sf + float(ridge) * eye_p, Sf.T @ Yf)
        mse = float(np.mean((Sc @ W - Yc) ** 2)) if Sc.shape[0] >= 4 else float(np.mean((Sf @ W - Yf) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_W = W
    return S @ best_W


def _eval_macro_w46_mse(mac: Any, x_seq: np.ndarray, s_seq: np.ndarray, o_seq: np.ndarray, origins: np.ndarray, H: int) -> float:
    n_roll = 6
    step_idx = np.array([3, 4, 5], dtype=np.int64)
    errs = []
    for u in origins:
        xm, _, _, _ = mac.rollout_macro_substepped(
            x_seq[int(u)], x_seq[int(u) - H], s_seq[int(u)], s_seq[int(u) - H], o_seq[int(u)],
            n_steps=n_roll, num_samples=1, stochastic=False, substep_bridge=False,
        )
        tgt = np.stack([x_seq[int(u) + 4 * H], x_seq[int(u) + 5 * H], x_seq[int(u) + 6 * H]], axis=0)
        errs.append(float(np.mean((xm[0, step_idx, :] - tgt) ** 2)))
    return float(np.mean(errs))


def _paired_bootstrap_ci(
    rows: Sequence[Mapping[str, Any]],
    diff_fn,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict[str, float]:
    by_anim: dict[str, list[float]] = {}
    for r in rows:
        by_anim.setdefault(str(r["animal_id"]), []).append(float(diff_fn(r)))
    vals = np.asarray([float(np.mean(v)) for v in by_anim.values()], dtype=np.float64)
    n_a = vals.size
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_a, size=n_a)
        boot[b] = float(np.mean(vals[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_animals": int(n_a),
        "mean": float(np.mean(vals)),
        "ci_95_lo": float(lo),
        "ci_95_hi": float(hi),
        "p_positive_frac": float(np.mean(boot > 0.0)),
    }


def _animal_mean(rows: Sequence[Mapping[str, Any]], fn) -> float:
    by_a: dict[str, list[float]] = {}
    for r in rows:
        by_a.setdefault(str(r["animal_id"]), []).append(float(fn(r)))
    return float(np.mean([float(np.mean(v)) for v in by_a.values()]))


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    recs = d712._load_toyoshima_all_24()
    full_views = []
    for r in recs:
        p = d712._prepare_regime_view(r, "full")
        x_salt = _fit_causal_salt_regressor(p["x"], r["first_frame"], r["half_period"], p["fs"], p["fe"], p["cs"], p["ce"])
        x_res = p["x"] - x_salt
        H = int(r["H_step"])
        eff_cyc = min(int(r["cycle_frames"]), max((p["fe"] - p["fs"]) // 3, H))
        hub_res = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_res[p["fs"] : p["fe"]], cycle_frames=eff_cyc)
        s_res, o_res = hub_res.transform(x_res)
        full_views.append({
            "rec": r,
            "p": p,
            "x_salt": x_salt,
            "x_res": x_res,
            "s_res": s_res,
            "o_res": o_res,
        })

    regime_records: dict[str, list[dict[str, Any]]] = {rg: [] for rg in REGIMES}
    sub_grid = (1.0, 0.75, 0.50, 0.25)
    corr_grid = (0.0, 0.10, 0.25, 0.50, 1.0)
    robustness_rows: list[dict[str, Any]] = []

    for idx_t, fv in enumerate(full_views):
        rec_t = fv["rec"]
        aid = rec_t["animal_id"]
        sid = str(rec_t["record_id"])
        H = int(rec_t["H_step"])
        train_fvs = [ov for ov in full_views if ov["rec"]["animal_id"] != aid]

        atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
            {"V": ov["p"]["chart"].components_, "labels": ov["rec"]["labels"]} for ov in train_fvs
        ])
        aligned_raw, aligned_res = [], []
        for ov in train_fvs:
            ovp = ov["p"]
            R_tr = atlas.align_animal(ovp["chart"].components_, ov["rec"]["labels"], mode="label_procrustes")["R"]
            f0, f1 = ovp["fs"], ovp["fe"]
            aligned_raw.append({
                "animal_id": ov["rec"]["animal_id"],
                "z_x_fit": atlas.rotate_macro_sequence(ovp["x"][f0:f1], R_tr),
                "z_s_fit": atlas.rotate_macro_sequence(ovp["s"][f0:f1], R_tr),
                "z_o_fit": atlas.rotate_macro_sequence(ovp["o"][f0:f1], R_tr),
            })
            aligned_res.append({
                "animal_id": ov["rec"]["animal_id"],
                "z_x_fit": atlas.rotate_macro_sequence(ov["x_res"][f0:f1], R_tr),
                "z_s_fit": atlas.rotate_macro_sequence(ov["s_res"][f0:f1], R_tr),
                "z_o_fit": atlas.rotate_macro_sequence(ov["o_res"][f0:f1], R_tr),
            })
        prior_raw = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_raw, step_frames=H)
        prior_res = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_res, step_frames=H)

        # Label robustness sweeps on full chart
        labels_full = list(rec_t["labels"])
        canon_pos = [i for i, l in enumerate(labels_full) if canonical_neuron_label(l)]
        al_full = atlas.align_animal(fv["p"]["chart"].components_, labels_full, mode="label_procrustes")
        al_id_full = atlas.align_animal(fv["p"]["chart"].components_, labels_full, mode="identity")

        rob_rec: dict[str, Any] = {
            "record_id": sid, "animal_id": aid,
            "identity_cos": al_id_full["cosine_sim"],
            "subsample": {}, "corrupt": {},
        }
        rng_r = np.random.default_rng(seed + 900 + idx_t)
        for kf in sub_grid:
            k_keep = max(int(round(kf * len(canon_pos))), 3)
            keep_set = set(rng_r.choice(canon_pos, size=min(k_keep, len(canon_pos)), replace=False).tolist())
            sub_lbls = [labels_full[i] if i in keep_set else "" for i in range(len(labels_full))]
            al_sub = atlas.align_animal(fv["p"]["chart"].components_, sub_lbls, mode="label_procrustes")
            # Evaluate cosine against atlas using ALL true shared labels (measuring alignment recovery!)
            R_sub = al_sub["R"]
            true_eval = atlas.align_animal(fv["p"]["chart"].components_, labels_full, mode="label_procrustes")
            # True cos under R_sub
            V_sc = fv["p"]["chart"].components_ * np.sqrt(len(labels_full))
            from decoder.multi_animal import _unique_label_positions
            lm = _unique_label_positions(labels_full)
            sh = sorted(l for l in lm if l in atlas.V_atlas_)
            Vs = np.stack([V_sc[lm[l]] for l in sh], axis=0) @ R_sub
            Vr = np.stack([atlas.V_atlas_[l] for l in sh], axis=0)
            cos_s = float(np.mean(np.sum(Vs * Vr, axis=1) / np.maximum(np.linalg.norm(Vs, axis=1) * np.linalg.norm(Vr, axis=1), 1e-12)))
            p0 = fv["p"]
            o0 = np.arange(max(p0["ts"], p0["fs"] + H), p0["te"] - 6 * H, H, dtype=np.int64)[::2][:6]
            mac_s = prior_raw.build_hierarchical_macro(
                p0["x"][p0["fs"]:p0["fe"]], p0["s"][p0["fs"]:p0["fe"]], p0["o"][p0["fs"]:p0["fe"]],
                p0["x"][p0["cs"]:p0["ce"]], p0["s"][p0["cs"]:p0["ce"]], p0["o"][p0["cs"]:p0["ce"]],
                R_sub, step_frames=H, mode="zero_shot", seed=seed + idx_t,
            )
            rob_rec["subsample"][f"{kf:.2f}"] = {"cos": cos_s, "zs_macro_mse": _eval_macro_w46_mse(mac_s, p0["x"], p0["s"], p0["o"], o0, H)}

        for cf in corr_grid:
            n_cor = int(round(cf * len(canon_pos)))
            cor_lbls = list(labels_full)
            if n_cor >= 2:
                cor_idx = rng_r.choice(canon_pos, size=n_cor, replace=False)
                perm = rng_r.permutation(cor_idx)
                for src_i, dst_i in zip(cor_idx.tolist(), perm.tolist()):
                    cor_lbls[src_i] = labels_full[dst_i]
            al_c = atlas.align_animal(fv["p"]["chart"].components_, cor_lbls, mode="label_procrustes")
            R_c = al_c["R"]
            Vs = np.stack([V_sc[lm[l]] for l in sh], axis=0) @ R_c
            cos_c = float(np.mean(np.sum(Vs * Vr, axis=1) / np.maximum(np.linalg.norm(Vs, axis=1) * np.linalg.norm(Vr, axis=1), 1e-12)))
            p0 = fv["p"]
            o0 = np.arange(max(p0["ts"], p0["fs"] + H), p0["te"] - 6 * H, H, dtype=np.int64)[::2][:6]
            mac_c = prior_raw.build_hierarchical_macro(
                p0["x"][p0["fs"]:p0["fe"]], p0["s"][p0["fs"]:p0["fe"]], p0["o"][p0["fs"]:p0["fe"]],
                p0["x"][p0["cs"]:p0["ce"]], p0["s"][p0["cs"]:p0["ce"]], p0["o"][p0["cs"]:p0["ce"]],
                R_c, step_frames=H, mode="zero_shot", seed=seed + idx_t,
            )
            rob_rec["corrupt"][f"{cf:.2f}"] = {"cos": cos_c, "zs_macro_mse": _eval_macro_w46_mse(mac_c, p0["x"], p0["s"], p0["o"], o0, H)}
        robustness_rows.append(rob_rec)

        for rg in REGIMES:
            p = fv["p"] if rg == "full" else d712._prepare_regime_view(rec_t, rg)
            fs, fe, cs, ce, ts, te = p["fs"], p["fe"], p["cs"], p["ce"], p["ts"], p["te"]
            cands = np.arange(max(ts, fs + H), te - 6 * H, H, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 6.0))) if cands.size else 1
            origins = cands[::stride][:6]
            rec_seed = seed + idx_t * 17 + len(rg)

            # Causal 4-harmonic SaltPhase_Only baseline on this regime's [fs:fe, cs:ce]
            x_salt_rg = _fit_causal_salt_regressor(p["x"], rec_t["first_frame"], rec_t["half_period"], fs, fe, cs, ce)
            w46_off = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
            salt_mse = float(np.mean([np.mean((x_salt_rg[int(u) + w46_off] - p["x"][int(u) + w46_off]) ** 2) for u in origins]))

            # Detrended residual coordinates for this regime
            xr_rg = p["x"] - x_salt_rg
            eff_cyc = min(int(rec_t["cycle_frames"]), max((fe - fs) // 3, H))
            hub_rg = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(xr_rg[fs:fe], cycle_frames=eff_cyc)
            sr_rg, or_rg = hub_rg.transform(xr_rg)

            al_proc = atlas.align_animal(p["chart"].components_, labels_full, mode="label_procrustes")
            al_id = atlas.align_animal(p["chart"].components_, labels_full, mode="identity")
            al_shuf = atlas.align_animal(p["chart"].components_, labels_full, mode="shuffled", seed=rec_seed)

            # Raw macro models
            m_loc_raw = prior_raw.build_hierarchical_macro(p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], al_proc["R"], H, "local_only", seed=rec_seed)
            m_zs_raw = prior_raw.build_hierarchical_macro(p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], al_proc["R"], H, "zero_shot", seed=rec_seed)
            m_hi_raw = prior_raw.build_hierarchical_macro(p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], al_proc["R"], H, "hierarchical", seed=rec_seed)

            # Salt-detrended residual macro models
            m_loc_res = prior_res.build_hierarchical_macro(xr_rg[fs:fe], sr_rg[fs:fe], or_rg[fs:fe], xr_rg[cs:ce], sr_rg[cs:ce], or_rg[cs:ce], al_proc["R"], H, "local_only", seed=rec_seed)
            m_zs_res = prior_res.build_hierarchical_macro(xr_rg[fs:fe], sr_rg[fs:fe], or_rg[fs:fe], xr_rg[cs:ce], sr_rg[cs:ce], or_rg[cs:ce], al_proc["R"], H, "zero_shot", seed=rec_seed)
            m_id_res = prior_res.build_hierarchical_macro(xr_rg[fs:fe], sr_rg[fs:fe], or_rg[fs:fe], xr_rg[cs:ce], sr_rg[cs:ce], or_rg[cs:ce], al_id["R"], H, "zero_shot", seed=rec_seed)
            m_sh_res = prior_res.build_hierarchical_macro(xr_rg[fs:fe], sr_rg[fs:fe], or_rg[fs:fe], xr_rg[cs:ce], sr_rg[cs:ce], or_rg[cs:ce], al_shuf["R"], H, "zero_shot", seed=rec_seed)

            row_rec = {
                "record_id": sid, "animal_id": aid,
                "align_cos_proc": al_proc["cosine_sim"],
                "align_cos_id": al_id["cosine_sim"],
                "align_cos_shuf": al_shuf["cosine_sim"],
                "raw": {
                    "SaltPhase_Only": salt_mse,
                    "LocalOnly": _eval_macro_w46_mse(m_loc_raw, p["x"], p["s"], p["o"], origins, H),
                    "ZeroShot_Shared_Aligned": _eval_macro_w46_mse(m_zs_raw, p["x"], p["s"], p["o"], origins, H),
                    "Hierarchical": _eval_macro_w46_mse(m_hi_raw, p["x"], p["s"], p["o"], origins, H),
                },
                "salt_detrended_resid": {
                    "LocalOnly_Resid": _eval_macro_w46_mse(m_loc_res, xr_rg, sr_rg, or_rg, origins, H),
                    "ZeroShot_Shared_Aligned_Resid": _eval_macro_w46_mse(m_zs_res, xr_rg, sr_rg, or_rg, origins, H),
                    "ZeroShot_Shared_Unaligned_Resid": _eval_macro_w46_mse(m_id_res, xr_rg, sr_rg, or_rg, origins, H),
                    "ZeroShot_Shared_Shuffled_Resid": _eval_macro_w46_mse(m_sh_res, xr_rg, sr_rg, or_rg, origins, H),
                },
            }
            regime_records[rg].append(row_rec)

        if (idx_t + 1) % 6 == 0 or idx_t + 1 == len(full_views):
            r10 = regime_records["10H"][-1]
            rf = regime_records["full"][-1]
            print(
                f"[D7.3] {idx_t+1:2d}/24 sid={sid:2s} | "
                f"10H Resid Loc={r10['salt_detrended_resid']['LocalOnly_Resid']:.3f}->ZS={r10['salt_detrended_resid']['ZeroShot_Shared_Aligned_Resid']:.3f} | "
                f"Full Raw Salt={rf['raw']['SaltPhase_Only']:.3f} Hier={rf['raw']['Hierarchical']:.3f}",
                flush=True,
            )

    # Summarize per regime (21 unique animals)
    phase_ablation_summary = {}
    for rg in REGIMES:
        rows_r = regime_records[rg]
        phase_ablation_summary[rg] = {
            "raw_macro_mse": {
                k: _animal_mean(rows_r, lambda r, k=k: r["raw"][k])
                for k in ("SaltPhase_Only", "LocalOnly", "ZeroShot_Shared_Aligned", "Hierarchical")
            },
            "salt_detrended_resid_mse": {
                k: _animal_mean(rows_r, lambda r, k=k: r["salt_detrended_resid"][k])
                for k in ("LocalOnly_Resid", "ZeroShot_Shared_Aligned_Resid", "ZeroShot_Shared_Unaligned_Resid", "ZeroShot_Shared_Shuffled_Resid")
            },
        }

    # 21-animal Paired Bootstrap 95% CIs
    full_rows = regime_records["full"]
    r10_rows = regime_records["10H"]
    r20_rows = regime_records["20H"]
    bootstrap_cis = {
        "align_cos_proc_minus_id": _paired_bootstrap_ci(full_rows, lambda r: r["align_cos_proc"] - r["align_cos_id"], seed=seed + 1),
        "align_cos_proc_minus_shuf": _paired_bootstrap_ci(full_rows, lambda r: r["align_cos_proc"] - r["align_cos_shuf"], seed=seed + 2),
        "raw_10H_local_minus_zeroshot_mse": _paired_bootstrap_ci(r10_rows, lambda r: r["raw"]["LocalOnly"] - r["raw"]["ZeroShot_Shared_Aligned"], seed=seed + 3),
        "raw_20H_local_minus_zeroshot_mse": _paired_bootstrap_ci(r20_rows, lambda r: r["raw"]["LocalOnly"] - r["raw"]["ZeroShot_Shared_Aligned"], seed=seed + 4),
        "resid_10H_local_minus_zeroshot_mse": _paired_bootstrap_ci(r10_rows, lambda r: r["salt_detrended_resid"]["LocalOnly_Resid"] - r["salt_detrended_resid"]["ZeroShot_Shared_Aligned_Resid"], seed=seed + 5),
        "resid_20H_local_minus_zeroshot_mse": _paired_bootstrap_ci(r20_rows, lambda r: r["salt_detrended_resid"]["LocalOnly_Resid"] - r["salt_detrended_resid"]["ZeroShot_Shared_Aligned_Resid"], seed=seed + 6),
        "full_raw_salt_minus_hier_mse": _paired_bootstrap_ci(full_rows, lambda r: r["raw"]["SaltPhase_Only"] - r["raw"]["Hierarchical"], seed=seed + 7),
        "full_resid_unaligned_minus_aligned_mse": _paired_bootstrap_ci(full_rows, lambda r: r["salt_detrended_resid"]["ZeroShot_Shared_Unaligned_Resid"] - r["salt_detrended_resid"]["ZeroShot_Shared_Aligned_Resid"], seed=seed + 8),
    }

    robustness_summary = {
        "identity_cos_mean": _animal_mean(robustness_rows, lambda r: r["identity_cos"]),
        "subsample": {
            f"{kf:.2f}": {
                "cos": _animal_mean(robustness_rows, lambda r, k=f"{kf:.2f}": r["subsample"][k]["cos"]),
                "zs_macro_mse": _animal_mean(robustness_rows, lambda r, k=f"{kf:.2f}": r["subsample"][k]["zs_macro_mse"]),
            }
            for kf in sub_grid
        },
        "corrupt": {
            f"{cf:.2f}": {
                "cos": _animal_mean(robustness_rows, lambda r, k=f"{cf:.2f}": r["corrupt"][k]["cos"]),
                "zs_macro_mse": _animal_mean(robustness_rows, lambda r, k=f"{cf:.2f}": r["corrupt"][k]["zs_macro_mse"]),
            }
            for cf in corr_grid
        },
    }

    pf_raw = phase_ablation_summary["full"]["raw_macro_mse"]
    p10_res = phase_ablation_summary["10H"]["salt_detrended_resid_mse"]
    p20_res = phase_ablation_summary["20H"]["salt_detrended_resid_mse"]
    pf_res = phase_ablation_summary["full"]["salt_detrended_resid_mse"]
    cor = robustness_summary["corrupt"]

    gates = {
        "aligned_zeroshot_and_hier_beat_salt_phase_baseline_full": bool(
            pf_raw["ZeroShot_Shared_Aligned"] < pf_raw["SaltPhase_Only"]
            and pf_raw["Hierarchical"] < pf_raw["SaltPhase_Only"]
        ),
        "salt_detrended_shared_beats_local_short_prefix": bool(
            p10_res["ZeroShot_Shared_Aligned_Resid"] < p10_res["LocalOnly_Resid"]
            and p20_res["ZeroShot_Shared_Aligned_Resid"] < p20_res["LocalOnly_Resid"]
            and bootstrap_cis["resid_10H_local_minus_zeroshot_mse"]["ci_95_lo"] > 0.0
        ),
        "salt_detrended_aligned_beats_unaligned_and_shuffled": bool(
            pf_res["ZeroShot_Shared_Aligned_Resid"] < pf_res["ZeroShot_Shared_Unaligned_Resid"]
            and pf_res["ZeroShot_Shared_Aligned_Resid"] < pf_res["ZeroShot_Shared_Shuffled_Resid"]
        ),
        "bootstrap_ci_confirms_alignment_and_short_gain": bool(
            bootstrap_cis["align_cos_proc_minus_id"]["ci_95_lo"] > 0.0
            and bootstrap_cis["align_cos_proc_minus_shuf"]["ci_95_lo"] > 0.0
            and bootstrap_cis["raw_10H_local_minus_zeroshot_mse"]["ci_95_lo"] > 0.0
            and bootstrap_cis["raw_20H_local_minus_zeroshot_mse"]["ci_95_lo"] > 0.0
        ),
        "subsampling_50pct_labels_retains_advantage": bool(
            robustness_summary["subsample"]["0.50"]["cos"] > 0.35
            and robustness_summary["subsample"]["0.50"]["cos"] > robustness_summary["identity_cos_mean"]
        ),
        "corruption_monotonic_degradation": bool(
            cor["0.00"]["cos"] > cor["0.50"]["cos"] > cor["1.00"]["cos"]
            and cor["0.10"]["cos"] > robustness_summary["identity_cos_mean"]
        ),
    }

    payload = {
        "schema": "magi_d.d7_3_alignment_and_phase_ablation.v1",
        "firewall": "strict_toyoshima_24rec_21animals_LOAO",
        "elapsed_s": float(time.perf_counter() - t0),
        "phase_ablation_summary": phase_ablation_summary,
        "bootstrap_21animals_ci95": bootstrap_cis,
        "label_robustness": robustness_summary,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D7.3 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
