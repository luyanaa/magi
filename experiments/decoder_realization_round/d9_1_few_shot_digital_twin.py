"""D9.1: Few-Shot Hierarchical Multi-Animal Digital Twin vs StochPersist / LocalOnly / Shared (Toyoshima 24 Rec / 21 Animals LOAO).

Firewall Guarantee:
  Evaluates ONLY the 24 verified Toyoshima recordings (21 unique animals) under strict
  Leave-One-Animal-Out (LOAO). Never touches HF_*, RawRandi, batch3_data, or the
  93 virgin b3=0 HF records.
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
    IntegratedMAGIDGenerator,
    MultiAnimalChartAtlas,
    PopulationPriorBundle,
    SharedMacroDynamicsPrior,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
import d5_1_2_baselines_and_calibration as d512  # noqa: E402
from d5_path_scoring import sampled_origin_scores  # noqa: E402
import d7_1_2_toyoshima_transfer as d712  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d9_1_few_shot_results.json"
REGIMES = ("5H", "10H", "20H", "30H", "full")


def _score_rollout_batch(
    bat: np.ndarray,  # (mc_draws, N_u, 6*H, C)
    p: Mapping[str, Any],
    origins: np.ndarray,
) -> dict[str, float]:
    H = int(p["H"])
    C = int(p["y_std"].shape[1])
    mc_draws = int(bat.shape[0])
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][int(u) + w46_offsets] for u in origins], axis=0)
    y_w46_true = y_chunks.reshape(-1, C)
    x_chunks = np.stack([p["x"][int(u) + w46_offsets] for u in origins], axis=0)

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


def _eval_integ_w46(
    gen: IntegratedMAGIDGenerator,
    p: Mapping[str, Any],
    origins: np.ndarray,
    seed: int,
    mc_draws: int = 32,
) -> dict[str, float]:
    H = int(p["H"])
    C = int(p["y_std"].shape[1])
    st_list = [gen.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    bat, _ = gen.rollout_simulate(
        IntegratedMAGIDGenerator._stack_batch_states(st_list, mc_draws),
        6,
        num_samples=mc_draws * origins.size,
        rng=np.random.default_rng(seed),
        stochastic=True,
    )
    bat = bat.reshape(mc_draws, origins.size, 6 * H, C)
    return _score_rollout_batch(bat, p, origins)


def _eval_hier_w46(
    htwin: HierarchicalMultiAnimalTwin,
    w_cal: np.ndarray,
    p: Mapping[str, Any],
    origins: np.ndarray,
    seed: int,
    mc_draws: int = 32,
) -> dict[str, float]:
    H = int(p["H"])
    C = int(p["y_std"].shape[1])
    bat = np.empty((mc_draws, origins.size, 6 * H, C), dtype=np.float64)
    for oi, u in enumerate(origins):
        ui = int(u)
        hb_u = htwin.initial_belief_at(
            ui, p["y_std"][: ui + 1], p["x"][: ui + 1], p["s"][: ui + 1], p["o"][: ui + 1],
            prior_lambda_weights=w_cal,
        )
        sim = htwin.simulate(hb_u, 6, num_samples=mc_draws, rng=np.random.default_rng(seed + oi), substep_bridge=True)
        bat[:, oi] = sim["y"]
    return _score_rollout_batch(bat, p, origins)


def _paired_bootstrap_ci(
    rows: Sequence[Mapping[str, Any]],
    diff_fn: Any,
    n_boot: int = 2000,
    seed: int = 20261207,
) -> dict[str, float]:
    by_anim: dict[str, list[float]] = {}
    for r in rows:
        by_anim.setdefault(str(r["animal_id"]), []).append(float(diff_fn(r)))
    vals = np.asarray([float(np.mean(v)) for v in by_anim.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = vals.size
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.mean(vals[idx]))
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

    arms = ("StochPersist", "LocalOnly", "Shared", "Hierarchical")
    metrics = ("macro_mse", "es_norm", "std_ratio", "joint_9d_cov90", "vs_05")
    regime_rows: dict[str, list[dict[str, Any]]] = {rg: [] for rg in REGIMES}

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
            p = fv["p"] if rg == "full" else d712._prepare_regime_view(rec_t, rg)
            fs, fe, cs, ce, ts, te = p["fs"], p["fe"], p["cs"], p["ce"], p["ts"], p["te"]
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            n_fit_steps = max((fe - fs) // H, 1)
            cands = np.arange(max(ts, fs + H), te - 6 * H, H, dtype=np.int64)
            stride = max(1, int(np.ceil(cands.size / 6.0))) if cands.size else 1
            origins = cands[::stride][:6]
            rec_seed = seed + idx_t * 23 + len(rg)

            htwin = HierarchicalMultiAnimalTwin(
                bundle, p["chart"], rec_t["labels"],
                yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=p["dt"], step_frames=H, align_mode="label_procrustes", seed=rec_seed,
            )
            prior_w = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=n_fit_steps)
            w_cal, cal_diag = htwin.calibrate_lambda_posterior_on_cal(
                p["y_std"][:ce], p["x"][:ce], p["s"][:ce], p["o"][:ce],
                fit_end=fe, cal_end=ce, log_lik_temp=2.5, prior_lambda_weights=prior_w,
            )

            arms_res = {
                "StochPersist": d712._eval_persist_w46(yf, yc, p, origins, seed=rec_seed + 1),
                "LocalOnly": _eval_integ_w46(htwin.base_gen, p, origins, seed=rec_seed + 2),
                "Shared": _eval_integ_w46(htwin.member_gens[-1], p, origins, seed=rec_seed + 3),
                "Hierarchical": _eval_hier_w46(htwin, w_cal, p, origins, seed=rec_seed + 4),
            }
            regime_rows[rg].append({
                "record_id": sid,
                "animal_id": aid,
                "n_fit_steps": n_fit_steps,
                "prior_mass_25": float(cal_diag["prior_mass_25"]),
                "expected_log_lambda": float(cal_diag["expected_log_lambda"]),
                "lambda_weights": w_cal.tolist(),
                "arms": arms_res,
            })

        if (idx_t + 1) % 6 == 0:
            r5 = regime_rows["5H"][-1]["arms"]
            rf = regime_rows["full"][-1]["arms"]
            print(
                f"[D9.1] {idx_t + 1:2d}/24 sid={sid:<2} | "
                f"5H MSE Loc={r5['LocalOnly']['macro_mse']:.3f}->Hier={r5['Hierarchical']['macro_mse']:.3f} | "
                f"full MSE Shared={rf['Shared']['macro_mse']:.3f}->Hier={rf['Hierarchical']['macro_mse']:.3f}",
                flush=True,
            )

    summary: dict[str, Any] = {}
    bootstrap: dict[str, Any] = {}
    for rg in REGIMES:
        rows_r = regime_rows[rg]
        by_anim_pm: dict[str, list[float]] = {}
        by_anim_el: dict[str, list[float]] = {}
        for r in rows_r:
            by_anim_pm.setdefault(str(r["animal_id"]), []).append(float(r["prior_mass_25"]))
            by_anim_el.setdefault(str(r["animal_id"]), []).append(float(r["expected_log_lambda"]))
        summary[rg] = {
            "arms": d712._aggregate_by_unique_animals(rows_r, arms, metrics),
            "mean_prior_mass_25": float(np.mean([float(np.mean(v)) for v in by_anim_pm.values()])),
            "mean_expected_log_lambda": float(np.mean([float(np.mean(v)) for v in by_anim_el.values()])),
        }
        bootstrap[rg] = {
            "local_minus_hier_macro_mse": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["LocalOnly"]["macro_mse"] - r["arms"]["Hierarchical"]["macro_mse"], seed=seed + len(rg)
            ),
            "local_minus_hier_es_norm": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["LocalOnly"]["es_norm"] - r["arms"]["Hierarchical"]["es_norm"], seed=seed + 100 + len(rg)
            ),
            "shared_minus_hier_macro_mse": _paired_bootstrap_ci(
                rows_r, lambda r: r["arms"]["Shared"]["macro_mse"] - r["arms"]["Hierarchical"]["macro_mse"], seed=seed + 200 + len(rg)
            ),
        }

    s5, s10, s20, s30, sf = (summary[rg]["arms"] for rg in REGIMES)
    gates = {
        "few_shot_5H_10H_hier_beats_local_and_persist": bool(
            s5["Hierarchical"]["macro_mse"] < s5["LocalOnly"]["macro_mse"]
            and s5["Hierarchical"]["macro_mse"] < s5["StochPersist"]["macro_mse"]
            and s10["Hierarchical"]["macro_mse"] < s10["LocalOnly"]["macro_mse"]
            and s10["Hierarchical"]["macro_mse"] < s10["StochPersist"]["macro_mse"]
        ),
        "short_prefix_20H_30H_hier_beats_local": bool(
            s20["Hierarchical"]["macro_mse"] < s20["LocalOnly"]["macro_mse"]
            and s30["Hierarchical"]["macro_mse"] < s30["LocalOnly"]["macro_mse"]
        ),
        "full_prefix_hier_beats_both_local_and_shared": bool(
            sf["Hierarchical"]["macro_mse"] <= sf["LocalOnly"]["macro_mse"]
            and sf["Hierarchical"]["macro_mse"] < sf["Shared"]["macro_mse"]
        ),
        "bootstrap_ci_5H_10H_gain_positive": bool(
            bootstrap["5H"]["local_minus_hier_macro_mse"]["ci_95_lo"] > 0.0
            and bootstrap["10H"]["local_minus_hier_macro_mse"]["ci_95_lo"] > 0.0
        ),
        "posterior_shrinkage_adapts_with_prefix_length": bool(
            summary["5H"]["mean_prior_mass_25"] > summary["full"]["mean_prior_mass_25"]
        ),
        "hierarchical_stdr_and_es_well_behaved": bool(
            0.85 <= sf["Hierarchical"]["std_ratio"] <= 1.25
            and sf["Hierarchical"]["es_norm"] <= sf["Shared"]["es_norm"]
            and s5["Hierarchical"]["es_norm"] < s5["LocalOnly"]["es_norm"]
        ),
    }

    payload = {
        "schema": "magi_d.d9_1_few_shot_digital_twin.v1",
        "firewall": "strict_toyoshima_24rec_21animals_LOAO",
        "elapsed_s": float(time.perf_counter() - t0),
        "summary_21animals": summary,
        "bootstrap_21animals_ci95": bootstrap,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted D9.1 in {payload['elapsed_s']:.1f}s | Gates ({sum(gates.values())}/{len(gates)}): {json.dumps(gates, indent=1)}")
    return payload


if __name__ == "__main__":
    run_benchmark()
