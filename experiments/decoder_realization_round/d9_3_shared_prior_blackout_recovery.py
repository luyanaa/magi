"""D9.3: Shared-Prior Blackout Recovery & Online Posterior Personalization (Toyoshima 24 Rec / 21 Animals LOAO).

Firewall Guarantee:
  Evaluates ONLY the 24 verified Toyoshima recordings (21 unique animals) under strict LOAO
  on short prefixes ("10H", "20H") with 60s sensor blackout. Never touches HF_*, RawRandi,
  batch3_data, or the 93 virgin b3=0 HF records.
"""
from __future__ import annotations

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
    HierarchicalMultiAnimalTwin,
    MAGIDDigitalTwin,
    MultiAnimalChartAtlas,
    PopulationPriorBundle,
    SharedMacroDynamicsPrior,
)
import d7_1_2_toyoshima_transfer as d712  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d9_3_blackout_recovery_results.json"
REGIMES = ("10H", "20H")


def _paired_bootstrap_ci(rows: Sequence[Mapping[str, Any]], diff_fn: Any, n_boot: int = 2000, seed: int = 20261207) -> dict[str, float]:
    by_anim: dict[str, list[float]] = {}
    for r in rows:
        by_anim.setdefault(str(r["animal_id"]), []).append(float(diff_fn(r)))
    vals = np.asarray([float(np.mean(v)) for v in by_anim.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = vals.size
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot[b] = float(np.mean(vals[rng.integers(0, n, size=n)]))
    return {
        "n_animals": int(n),
        "mean": float(np.mean(vals)),
        "ci_95_lo": float(np.percentile(boot, 2.5)),
        "ci_95_hi": float(np.percentile(boot, 97.5)),
        "p_positive_frac": float(np.mean(boot > 0.0)),
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    recs = d712._load_toyoshima_all_24()
    full_views = [{"rec": r, "p": d712._prepare_regime_view(r, "full")} for r in recs]

    arms = (
        "LocalOnly_KF",
        "Shared_ZeroShot_KF",
        "Hierarchical_Online_KF",
        "Hierarchical_FrozenLambda_Ablation",
    )
    metrics = (
        "blackout_macro_rmse",
        "blackout_channel_rmse",
        "blackout_cov90",
        "rec_block1_macro_rmse",
        "rec_1to3_macro_rmse",
        "rec_1to3_channel_rmse",
        "steady_macro_rmse",
        "steady_channel_rmse",
        "steady_cov90",
        "recovery_time_blocks",
    )
    regime_rows: dict[str, list[dict[str, Any]]] = {rg: [] for rg in REGIMES}
    max_blackout_lambda_err = 0.0

    for idx_t, fv in enumerate(full_views):
        rec_t = fv["rec"]
        aid = rec_t["animal_id"]
        sid = str(rec_t["record_id"])
        H = int(rec_t["H_step"])
        train_fvs = [ov for ov in full_views if ov["rec"]["animal_id"] != aid]

        atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit([
            {"V": ov["p"]["chart"].components_, "labels": ov["rec"]["labels"]} for ov in train_fvs
        ])
        aligned_train = []
        for ov in train_fvs:
            ovp = ov["p"]
            R_tr = atlas.align_animal(ovp["chart"].components_, ov["rec"]["labels"], mode="label_procrustes")["R"]
            fs_o, fe_o = ovp["fs"], ovp["fe"]
            aligned_train.append({
                "animal_id": ov["rec"]["animal_id"],
                "z_x_fit": atlas.rotate_macro_sequence(ovp["x"][fs_o:fe_o], R_tr),
                "z_s_fit": atlas.rotate_macro_sequence(ovp["s"][fs_o:fe_o], R_tr),
                "z_o_fit": atlas.rotate_macro_sequence(ovp["o"][fs_o:fe_o], R_tr),
            })
        prior_loao = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_train, step_frames=H)
        bundle = PopulationPriorBundle(
            atlas=atlas,
            dynamics_prior=prior_loao,
            lambda_grid=(0.0, 4.0, 25.0, 100.0, float("inf")),
        )

        for rg in REGIMES:
            p = d712._prepare_regime_view(rec_t, rg)
            fs, fe, cs, ce, ts, te = p["fs"], p["fe"], p["cs"], p["ce"], p["ts"], p["te"]
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            n_fit_steps = max((fe - fs) // H, 1)
            rec_seed = seed + idx_t * 31 + len(rg)

            htwin = HierarchicalMultiAnimalTwin(
                bundle, p["chart"], rec_t["labels"],
                yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=p["dt"], step_frames=H, align_mode="label_procrustes", seed=rec_seed,
            )
            prior_w = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=n_fit_steps)
            w_cal, _ = htwin.calibrate_lambda_posterior_on_cal(
                p["y_std"][:ce], p["x"][:ce], p["s"][:ce], p["o"][:ce],
                fit_end=fe, cal_end=ce, log_lik_temp=2.5, prior_lambda_weights=prior_w,
            )

            t_loc = MAGIDDigitalTwin(htwin.base_gen)
            t_sh = MAGIDDigitalTwin(htwin.member_gens[-1])

            y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
            u0 = max(ts, fs + H)
            avail = (te - (u0 + 1)) // H
            obs_mask, _ = d81._schedule_masks(avail, "blackout_60s")
            n_blocks = int(obs_mask.size)

            b_loc = t_loc.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            b_sh = t_sh.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            hb_on = htwin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1], prior_lambda_weights=w_cal)
            hb_fz = hb_on.copy()

            rows_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
            for k in range(n_blocks):
                sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
                yb = y_std[sl]
                xt = x[u0 + (k + 1) * H]
                is_obs = bool(obs_mask[k])

                # 1. LocalOnly_KF
                _, m_loc = t_loc.predict_block(b_loc)
                b_loc, _ = t_loc.assimilate_block(b_loc, yb if is_obs else None)
                # 2. Shared_ZeroShot_KF
                _, m_sh = t_sh.predict_block(b_sh)
                b_sh, _ = t_sh.assimilate_block(b_sh, yb if is_obs else None)
                # 3. Hierarchical_Online_KF
                w_before = hb_on.lambda_weights.copy()
                _, m_on = htwin.predict_block(hb_on)
                hb_on, _ = htwin.assimilate_block(hb_on, yb if is_obs else None, log_lik_temp=2.5)
                if not is_obs:
                    max_blackout_lambda_err = max(max_blackout_lambda_err, float(np.max(np.abs(hb_on.lambda_weights - w_before))))
                # 4. Hierarchical_FrozenLambda_Ablation
                _, m_fz = htwin.predict_block(hb_fz)
                hb_fz, _ = htwin.assimilate_block(hb_fz, yb if is_obs else None, log_lik_temp=2.5)
                hb_fz.lambda_weights = w_cal.copy()

                for aname, mom in (
                    ("LocalOnly_KF", m_loc),
                    ("Shared_ZeroShot_KF", m_sh),
                    ("Hierarchical_Online_KF", m_on),
                    ("Hierarchical_FrozenLambda_Ablation", m_fz),
                ):
                    std_y = np.sqrt(np.maximum(mom["y_var_diag"], 1e-10))
                    rows_arm[aname].append({
                        "macro_rmse": float(np.sqrt(np.mean((mom["x_end_mean"] - xt) ** 2))),
                        "channel_rmse": float(np.sqrt(np.mean((mom["y_mean"] - yb) ** 2))),
                        "cov90": float(np.mean(np.abs(yb - mom["y_mean"]) <= 1.6448536 * std_y)),
                    })

            blk_idx = np.flatnonzero(~obs_mask)
            last_blk = int(blk_idx[-1])
            after_rec1 = min(last_blk + 2, n_blocks - 1)
            rec_1to3 = slice(after_rec1, min(after_rec1 + 3, n_blocks))
            steady_sl = slice(after_rec1, n_blocks)

            # Threshold relative to steady LocalOnly/Shared reference so all arms share same bar
            ref_steady = float(np.mean([r["macro_rmse"] for r in rows_arm["Shared_ZeroShot_KF"][steady_sl]]))
            thr_rec = 1.15 * ref_steady

            arms_out: dict[str, dict[str, float]] = {}
            for aname in arms:
                rlist = rows_arm[aname]
                b_rows = [rlist[i] for i in blk_idx]
                r3_rows = rlist[rec_1to3]
                st_rows = rlist[steady_sl]
                r1_row = rlist[after_rec1]

                rec_t_blk = float(len(st_rows))
                for j, rr in enumerate(st_rows):
                    if rr["macro_rmse"] <= thr_rec:
                        rec_t_blk = float(j + 1)
                        break

                arms_out[aname] = {
                    "blackout_macro_rmse": float(np.mean([r["macro_rmse"] for r in b_rows])),
                    "blackout_channel_rmse": float(np.mean([r["channel_rmse"] for r in b_rows])),
                    "blackout_cov90": float(np.mean([r["cov90"] for r in b_rows])),
                    "rec_block1_macro_rmse": float(r1_row["macro_rmse"]),
                    "rec_1to3_macro_rmse": float(np.mean([r["macro_rmse"] for r in r3_rows])),
                    "rec_1to3_channel_rmse": float(np.mean([r["channel_rmse"] for r in r3_rows])),
                    "steady_macro_rmse": float(np.mean([r["macro_rmse"] for r in st_rows])),
                    "steady_channel_rmse": float(np.mean([r["channel_rmse"] for r in st_rows])),
                    "steady_cov90": float(np.mean([r["cov90"] for r in st_rows])),
                    "recovery_time_blocks": rec_t_blk,
                }

            tv_shift = 0.5 * float(np.sum(np.abs(hb_on.lambda_weights - w_cal)))
            regime_rows[rg].append({
                "record_id": sid,
                "animal_id": aid,
                "lambda_weight_tv_shift": tv_shift,
                "arms": arms_out,
            })

        if (idx_t + 1) % 6 == 0:
            r10 = regime_rows["10H"][-1]["arms"]
            print(
                f"[D9.3] {idx_t + 1:2d}/24 sid={sid:<2} | "
                f"10H Blackout Macro Loc={r10['LocalOnly_KF']['blackout_macro_rmse']:.3f}->Hier={r10['Hierarchical_Online_KF']['blackout_macro_rmse']:.3f} | "
                f"Rec1-3 Loc={r10['LocalOnly_KF']['rec_1to3_macro_rmse']:.3f}->Hier={r10['Hierarchical_Online_KF']['rec_1to3_macro_rmse']:.3f}",
                flush=True,
            )

    summary: dict[str, Any] = {}
    bootstrap: dict[str, Any] = {}
    for rg in REGIMES:
        rows_r = regime_rows[rg]
        by_anim_tv: dict[str, list[float]] = {}
        for r in rows_r:
            by_anim_tv.setdefault(str(r["animal_id"]), []).append(float(r["lambda_weight_tv_shift"]))
        summary[rg] = {
            "arms": d712._aggregate_by_unique_animals(rows_r, arms, metrics),
            "mean_lambda_tv_shift": float(np.mean([float(np.mean(v)) for v in by_anim_tv.values()])),
        }
        bootstrap[rg] = {
            "blackout_macro_local_minus_hier": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["LocalOnly_KF"]["blackout_macro_rmse"] - r["arms"]["Hierarchical_Online_KF"]["blackout_macro_rmse"],
                seed=seed + len(rg),
            ),
            "rec_1to3_macro_local_minus_hier": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["LocalOnly_KF"]["rec_1to3_macro_rmse"] - r["arms"]["Hierarchical_Online_KF"]["rec_1to3_macro_rmse"],
                seed=seed + 100 + len(rg),
            ),
            "steady_macro_local_minus_hier": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["LocalOnly_KF"]["steady_macro_rmse"] - r["arms"]["Hierarchical_Online_KF"]["steady_macro_rmse"],
                seed=seed + 200 + len(rg),
            ),
        }

    s10 = summary["10H"]["arms"]
    s20 = summary["20H"]["arms"]
    gates = {
        "blackout_zero_obs_lambda_invariance": bool(max_blackout_lambda_err == 0.0),
        "short_10H_hier_beats_local_during_blackout": bool(
            s10["Hierarchical_Online_KF"]["blackout_macro_rmse"] < s10["LocalOnly_KF"]["blackout_macro_rmse"]
            and s10["Hierarchical_Online_KF"]["blackout_channel_rmse"] < s10["LocalOnly_KF"]["blackout_channel_rmse"]
        ),
        "short_10H_hier_beats_local_in_recovery": bool(
            s10["Hierarchical_Online_KF"]["rec_1to3_macro_rmse"] < s10["LocalOnly_KF"]["rec_1to3_macro_rmse"]
            and s10["Hierarchical_Online_KF"]["steady_macro_rmse"] < s10["LocalOnly_KF"]["steady_macro_rmse"]
        ),
        "short_20H_hier_beats_local_blackout_and_recovery": bool(
            s20["Hierarchical_Online_KF"]["blackout_macro_rmse"] < s20["LocalOnly_KF"]["blackout_macro_rmse"]
            and s20["Hierarchical_Online_KF"]["rec_1to3_macro_rmse"] < s20["LocalOnly_KF"]["rec_1to3_macro_rmse"]
        ),
        "bootstrap_ci_10H_blackout_and_recovery_positive": bool(
            bootstrap["10H"]["blackout_macro_local_minus_hier"]["ci_95_lo"] > 0.0
            and bootstrap["10H"]["rec_1to3_macro_local_minus_hier"]["ci_95_lo"] > 0.0
        ),
        "online_personalization_active_and_safe": bool(
            summary["10H"]["mean_lambda_tv_shift"] > 0.05
            and s10["Hierarchical_Online_KF"]["steady_macro_rmse"] <= 1.01 * s10["Hierarchical_FrozenLambda_Ablation"]["steady_macro_rmse"]
        ),
    }

    payload = {
        "schema": "magi_d.d9_3_shared_prior_blackout_recovery.v1",
        "firewall": "strict_toyoshima_24rec_21animals_LOAO",
        "elapsed_s": float(time.perf_counter() - t0),
        "max_blackout_lambda_err": float(max_blackout_lambda_err),
        "summary_21animals": summary,
        "bootstrap_21animals_ci95": bootstrap,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted D9.3 in {payload['elapsed_s']:.1f}s | Gates ({sum(gates.values())}/{len(gates)}): {json.dumps(gates, indent=1)}")
    return payload


if __name__ == "__main__":
    run_benchmark()
