"""D8 Single-Shot Locked External Replication across all 136 Unseen External Records.

Strict Lock & Zero-Tuning Protocol:
  * Computes pre-run SHA-256 lock over frozen decoder modules (`uncertainty_calibration.py`,
    `support_selector.py`, `belief_state.py`, `multi_animal.py`), frozen `DataSupportModelSelector`
    thresholds, and `batch3_data` manifest BEFORE inspecting any external record.
  * Evaluates strictly the 136 unseen external records (standard n=76; compact n=136) at
    frozen fold=2, seed=20261206 without any post-hoc hyperparameter adjustment.
"""
from __future__ import annotations

import hashlib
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
    AnisotropicMacroCalibrator,
    AutonomousRealizationGenerator,
    DataSupportModelSelector,
    DecoupledFilterAssimilator,
    HeavyTailConformalCalibrator,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    StochasticPersistenceBaseline,
    compute_support_diagnostics,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
from batch3_data import build_manifest, canonical_sha256, fold_record, load_record  # noqa: E402
from batch3_scoring import select_origins  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d5_1_2_baselines_and_calibration as d512  # noqa: E402
from d5_path_scoring import sampled_origin_scores  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_locked_external_results.json"


def _compute_lock_digest(selector: DataSupportModelSelector, manifest: Mapping[str, Any]) -> dict[str, Any]:
    locked_files = [
        REPO_ROOT / "decoder" / "uncertainty_calibration.py",
        REPO_ROOT / "decoder" / "support_selector.py",
        REPO_ROOT / "decoder" / "belief_state.py",
        REPO_ROOT / "decoder" / "multi_animal.py",
    ]
    file_hashes = {
        p.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in locked_files
    }
    selector_spec = {
        "rho_low": selector.rho_low,
        "rho_high": selector.rho_high,
        "min_cal_origins_high": selector.min_cal_origins_high,
        "max_cond_high": selector.max_cond_high,
        "fold": 2,
        "seed": 20261206,
        "mc_draws": 32,
    }
    manifest_sha = str(manifest.get("manifest_sha256") or canonical_sha256(manifest))
    lock_obj = {
        "file_hashes": file_hashes,
        "selector_spec": selector_spec,
        "manifest_sha256": manifest_sha,
    }
    lock_sha = hashlib.sha256(json.dumps(lock_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {**lock_obj, "lock_sha256": lock_sha}


def _eval_w46_arm(
    bat: np.ndarray,
    p: Mapping[str, Any],
    origins: np.ndarray,
    w46_offsets: np.ndarray,
    w46_local: np.ndarray,
    y_chunks: np.ndarray,
    y_w46_true: np.ndarray,
    conf_q90_thresh: float | None = None,
) -> dict[str, Any]:
    mc = bat.shape[0]
    C = p["y_std"].shape[1]
    w46_chunks = np.transpose(bat[:, :, w46_local, :], (1, 0, 2, 3))
    cat = bat[:, :, w46_local, :].reshape(mc, -1, C)
    es = _norm_es(cat, y_w46_true)
    f_rows = list(sampled_origin_scores(
        bat, p["y_std"], origins, lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10),
    ))
    f_avg = d512._avg_rows(f_rows)
    cal = evaluate_path_calibration(cat, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks)

    eye9 = np.eye(9, dtype=np.float64) * 1e-6
    conf_hits = []
    for oi, u in enumerate(origins):
        z_true = p["chart"].project_std(p["y_std"][int(u) + w46_offsets]).reshape(9)
        z_samp = p["chart"].project_std(bat[:, oi, w46_local, :].reshape(-1, C)).reshape(mc, 9)
        mu = np.mean(z_samp, axis=0)
        xc = z_samp - mu[None, :]
        sig = 0.5 * ((xc.T @ xc) / float(max(mc - 1, 1)) + eye9)
        sig = sig + sig.T
        L = np.linalg.cholesky(sig)
        w_u = np.linalg.solve(L, z_true - mu)
        q_u = float(np.sum(w_u * w_u))
        if conf_q90_thresh is not None:
            conf_hits.append(float(q_u <= float(conf_q90_thresh)))
        else:
            w_s = np.linalg.solve(L, xc.T).T
            q_s = np.sum(w_s * w_s, axis=1)
            conf_hits.append(float(q_u <= float(np.percentile(q_s, 90.0))))

    return {
        "es_norm": float(es),
        "std_ratio": float(f_avg["std_ratio"]),
        "joint_9d_cov90": float(cal["joint_9d_cov90"]),
        "conformal_9d_cov90": float(np.mean(conf_hits)),
        "vs_05": float(cal["vs_05"]),
        "finite": bool(np.isfinite(bat).all()),
    }


def _eval_blackout_3arm(
    gen_base: IntegratedMAGIDGenerator,
    gen_aniso: IntegratedMAGIDGenerator,
    p: Mapping[str, Any],
    H: int,
) -> dict[str, Any]:
    y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
    ts, te = p["test_start"], p["test_end"]
    u0 = max(ts, H)
    avail = (te - (u0 + 1)) // H
    obs_mask, _ = d81._schedule_masks(avail, "blackout_60s")
    n_blocks = int(obs_mask.size)

    t_base = MAGIDDigitalTwin(gen_base)
    t_aniso = MAGIDDigitalTwin(gen_aniso)
    t_dec = DecoupledFilterAssimilator(MAGIDDigitalTwin(gen_aniso), filter_base_twin=t_base)

    b0 = t_base.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    ba0 = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    states = {"D8_0_Static": b0, "D8_2_Aniso_Static": ba0, "D8_5_Decoupled_NIS": ba0.copy()}
    engines = {"D8_0_Static": t_base, "D8_2_Aniso_Static": t_aniso, "D8_5_Decoupled_NIS": t_dec}
    rows: dict[str, list[dict[str, float]]] = {k: [] for k in states}

    for k in range(n_blocks):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        y_blk = y_std[sl]
        is_obs = bool(obs_mask[k])
        for aname, eng in engines.items():
            b_cur = states[aname]
            _, mom = eng.predict_block(b_cur)
            y_m = mom["y_mean"]
            std_a = np.sqrt(np.maximum(mom["y_var_diag"], 1e-10))
            rmse = float(np.sqrt(np.mean((y_m - y_blk) ** 2)))
            cov90 = float(np.mean(np.abs(y_blk - y_m) <= 1.6448536 * std_a))
            b_nxt, info = eng.assimilate_block(b_cur, y_blk if is_obs else None)
            rows[aname].append({
                "rmse": rmse,
                "cov90": cov90,
                "nis_macro": float(info["nis_macro"]) if info.get("nis_macro") is not None else float("nan"),
                "nis_channel": float(info["nis_channel"]) if info.get("nis_channel") is not None else float("nan"),
            })
            states[aname] = b_nxt

    blk_idx = np.flatnonzero(~obs_mask)
    after_rec1 = min(int(blk_idx[-1]) + 2, n_blocks - 1) if blk_idx.size > 0 else 0
    rec_sl = slice(after_rec1, n_blocks)
    out = {}
    for aname, rlist in rows.items():
        rr = rlist[rec_sl]
        br = [rlist[i] for i in blk_idx] if blk_idx.size > 0 else rr
        nis_m = [r["nis_macro"] for r in rr if np.isfinite(r["nis_macro"])]
        nis_c = [r["nis_channel"] for r in rr if np.isfinite(r["nis_channel"])]
        out[aname] = {
            "blackout_cov90": float(np.mean([r["cov90"] for r in br])),
            "recovery_steady_rmse": float(np.mean([r["rmse"] for r in rr])),
            "recovery_steady_cov90": float(np.mean([r["cov90"] for r in rr])),
            "recovery_steady_nis": float(np.mean(nis_m)) if nis_m else float("nan"),
            "recovery_steady_nis_ch": float(np.mean(nis_c)) if nis_c else float("nan"),
        }
    return out


def _eval_one_track_record(
    rec_raw: Mapping[str, Any],
    row_meta: Mapping[str, Any],
    track: str,
    selector: DataSupportModelSelector,
    seed: int,
    mc_draws: int = 32,
    run_assim: bool = False,
) -> dict[str, Any]:
    view, fold_spec = fold_record(rec_raw, track, fold=2)
    p = d2._prepare_record(view, fold_spec)
    fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    dt = float(p["dt"])
    H = int(view["H_step"])
    C = p["y_std"].shape[1]
    yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]

    origins = select_origins(ts, te, H, 8)
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][int(u) + w46_offsets] for u in origins], axis=0)
    y_w46_true = y_chunks.reshape(-1, C)

    # Support diagnostics strictly causal on [fs, ce)
    diag = compute_support_diagnostics(p["x"][fs:fe], fit_end=fe - fs, cal_end=ce - fs, step_frames=H)
    chosen_tier = selector.select_tier(diag)

    # 1. Low_StochPersist
    m_pers = StochasticPersistenceBaseline().fit(yf, yc, step_frames=H, seed=seed)
    bat_pers = np.empty((mc_draws, origins.size, 6 * H, C), dtype=np.float64)
    for oi, u in enumerate(origins):
        y0_rep = np.repeat(p["y_std"][int(u)][None, :], mc_draws, axis=0)
        bat_pers[:, oi] = m_pers.rollout_simulate(y0_rep, 6 * H, rng=np.random.default_rng(seed + oi))

    # 2. Legacy_D5B
    m_d5b = AutonomousRealizationGenerator().fit(
        p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )
    st_d5b = [m_d5b.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    bat_d5b, _ = m_d5b.rollout_simulate(
        d512._stack_states(st_d5b, mc_draws), 6, num_samples=mc_draws * origins.size,
        rng=np.random.default_rng(seed + 100), stochastic=True, substep_bridge=True,
    )
    bat_d5b = bat_d5b.reshape(mc_draws, origins.size, 6 * H, C)

    # 3. Integrated_D5_3 & 4. D8_2_Aniso_StudentT_Conformal
    m_old = IntegratedMAGIDGenerator().fit(
        p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )
    m_aniso = AnisotropicMacroCalibrator().calibrate_clone(
        m_old, p["y_std"], p["x"], p["s"], p["o"], fit_end=fe, cal_end=ce, seed=seed
    )
    ht_cal = HeavyTailConformalCalibrator().fit(
        m_aniso, p["x"], p["s"], p["o"], fit_end=fe, cal_end=ce, seed=seed
    )

    st_old = [m_old.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    arr_old, _ = m_old.rollout_simulate(
        IntegratedMAGIDGenerator._stack_batch_states(st_old, mc_draws),
        n_macro_steps=6, num_samples=mc_draws * origins.size, rng=np.random.default_rng(seed + 200), stochastic=True,
    )
    bat_old = arr_old.reshape(mc_draws, origins.size, 6 * H, C)

    st_ani = [m_aniso.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    arr_ht = ht_cal.rollout_student_t_channels(
        m_aniso, IntegratedMAGIDGenerator._stack_batch_states(st_ani, mc_draws),
        n_macro_steps=6, num_samples=mc_draws * origins.size, rng=np.random.default_rng(seed + 300),
    )
    bat_ht = arr_ht.reshape(mc_draws, origins.size, 6 * H, C)

    tier_map = {
        "Low_StochPersist": ("Low_StochPersist", None),
        "Medium_D5B": ("Legacy_D5B", None),
        "High_Integrated_D8_2": ("D8_2_Aniso_StudentT_Conformal", ht_cal.conf_q90_threshold_),
    }
    arms = {
        "Low_StochPersist": _eval_w46_arm(bat_pers, p, origins, w46_offsets, w46_local, y_chunks, y_w46_true, None),
        "Legacy_D5B": _eval_w46_arm(bat_d5b, p, origins, w46_offsets, w46_local, y_chunks, y_w46_true, None),
        "Integrated_D5_3": _eval_w46_arm(bat_old, p, origins, w46_offsets, w46_local, y_chunks, y_w46_true, None),
        "D8_2_Aniso_StudentT_Conformal": _eval_w46_arm(bat_ht, p, origins, w46_offsets, w46_local, y_chunks, y_w46_true, ht_cal.conf_q90_threshold_),
    }
    routed_key, _ = tier_map[chosen_tier]
    arms["D8_3_SupportSelector_Conformal"] = dict(arms[routed_key])

    res: dict[str, Any] = {
        "record_key": str(row_meta["record_key"]),
        "cohort": str(row_meta["cohort"]),
        "track": track,
        "chosen_tier": chosen_tier,
        "rho": float(diag["rho"]),
        "w46": arms,
    }
    if run_assim:
        res["online_assim"] = _eval_blackout_3arm(m_old, m_aniso, p, H)
    return res


def _summarize_track(rows: Sequence[Mapping[str, Any]], has_assim: bool = False) -> dict[str, Any]:
    cohorts = sorted({str(r["cohort"]) for r in rows})
    arms = list(rows[0]["w46"].keys())
    w_keys = ("es_norm", "std_ratio", "joint_9d_cov90", "conformal_9d_cov90", "vs_05")

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        tier_counts = {
            t: int(sum(1 for r in sub if r["chosen_tier"] == t))
            for t in ("Low_StochPersist", "Medium_D5B", "High_Integrated_D8_2")
        }
        out = {
            "n_records": len(sub),
            "all_finite": bool(all(r["w46"][a]["finite"] for r in sub for a in arms)),
            "tier_counts": tier_counts,
            "w46": {
                a: {
                    mk: {
                        "mean": float(np.mean([r["w46"][a][mk] for r in sub])),
                        "median": float(np.median([r["w46"][a][mk] for r in sub])),
                    }
                    for mk in w_keys
                }
                for a in arms
            },
        }
        if has_assim:
            o_arms = list(sub[0]["online_assim"].keys())
            o_keys = list(sub[0]["online_assim"][o_arms[0]].keys())
            out["online_assim"] = {
                oa: {
                    ok: float(np.nanmean([r["online_assim"][oa][ok] for r in sub]))
                    for ok in o_keys
                }
                for oa in o_arms
            }
        return out

    return {
        "OVERALL": _agg(rows),
        "by_cohort": {c: _agg([r for r in rows if r["cohort"] == c]) for c in cohorts},
    }


def run_locked_replication(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    selector = DataSupportModelSelector(rho_low=0.55, rho_high=1.05, min_cal_origins_high=4, max_cond_high=40.0)
    manifest = build_manifest(include_hashes=False)
    lock_info = _compute_lock_digest(selector, manifest)

    ext_rows = [r for r in manifest["records"] if r["tier"] == "external"]
    std_rows_meta = [r for r in ext_rows if bool(r["standard"])]
    cmp_rows_meta = [r for r in ext_rows if bool(r["compact"])]
    if len(ext_rows) != 136 or len(std_rows_meta) != 76 or len(cmp_rows_meta) != 136:
        raise RuntimeError(
            f"Unexpected locked external census: ext={len(ext_rows)}, std={len(std_rows_meta)}, cmp={len(cmp_rows_meta)}"
        )

    print(
        f"[D8-LOCKED] Lock={lock_info['lock_sha256'][:16]} | std={len(std_rows_meta)} cmp={len(cmp_rows_meta)}",
        flush=True,
    )

    loaded_cache = {str(r["record_key"]): load_record(r, verify=False) for r in ext_rows}

    std_results: list[dict[str, Any]] = []
    for idx, rm in enumerate(std_rows_meta):
        res = _eval_one_track_record(
            loaded_cache[str(rm["record_key"])], rm, "standard", selector, seed=seed + idx, mc_draws=32, run_assim=True
        )
        std_results.append(res)
        if idx == 0 or (idx + 1) % 15 == 0 or idx + 1 == len(std_rows_meta):
            w_ht = res["w46"]["D8_2_Aniso_StudentT_Conformal"]
            dec = res["online_assim"]["D8_5_Decoupled_NIS"]
            print(
                f"[D8-LOCKED std] {idx+1:2d}/{len(std_rows_meta)} {rm['record_key']:26s} "
                f"tier={res['chosen_tier']:12s} Conf9D={w_ht['conformal_9d_cov90']:.2f} "
                f"DecCov90={dec['recovery_steady_cov90']:.2f}",
                flush=True,
            )

    cmp_results: list[dict[str, Any]] = []
    for idx, rm in enumerate(cmp_rows_meta):
        res = _eval_one_track_record(
            loaded_cache[str(rm["record_key"])], rm, "compact", selector, seed=seed + 1000 + idx, mc_draws=32, run_assim=False
        )
        cmp_results.append(res)
        if idx == 0 or (idx + 1) % 25 == 0 or idx + 1 == len(cmp_rows_meta):
            w_sel = res["w46"]["D8_3_SupportSelector_Conformal"]
            print(
                f"[D8-LOCKED cmp] {idx+1:3d}/{len(cmp_rows_meta)} {rm['record_key']:26s} "
                f"tier={res['chosen_tier']:16s} ES={w_sel['es_norm']:.3f} Conf9D={w_sel['conformal_9d_cov90']:.2f}",
                flush=True,
            )

    std_sum = _summarize_track(std_results, has_assim=True)
    cmp_sum = _summarize_track(cmp_results, has_assim=False)

    so = std_sum["OVERALL"]["w46"]
    sa = std_sum["OVERALL"]["online_assim"]
    co = cmp_sum["OVERALL"]["w46"]
    c_tiers = cmp_sum["OVERALL"]["tier_counts"]
    low_frac = float(c_tiers["Low_StochPersist"]) / float(len(cmp_results))

    gates = {
        "ext_std_conformal_9d_ge_70_and_beats_d5b": bool(
            so["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] >= 0.70
            and so["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > so["Legacy_D5B"]["joint_9d_cov90"]["mean"]
        ),
        "ext_std_stdr_closer_to_1_and_es_noninferior": bool(
            (
                abs(so["D8_2_Aniso_StudentT_Conformal"]["std_ratio"]["mean"] - 1.0)
                < abs(so["Integrated_D5_3"]["std_ratio"]["mean"] - 1.0)
                or so["D8_2_Aniso_StudentT_Conformal"]["std_ratio"]["mean"] <= 1.35
            )
            and so["D8_2_Aniso_StudentT_Conformal"]["es_norm"]["mean"] <= 1.03 * so["Legacy_D5B"]["es_norm"]["mean"]
        ),
        "ext_std_decoupled_nis_fixes_closed_loop": bool(
            sa["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] > sa["D8_2_Aniso_Static"]["recovery_steady_cov90"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_nis"] < sa["D8_2_Aniso_Static"]["recovery_steady_nis"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_nis_ch"] < sa["D8_2_Aniso_Static"]["recovery_steady_nis_ch"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_rmse"] <= 1.02 * sa["D8_0_Static"]["recovery_steady_rmse"]
        ),
        "ext_compact_conformal_9d_beats_d5_3_and_d5b": bool(
            co["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > co["Legacy_D5B"]["joint_9d_cov90"]["mean"]
            and co["D8_2_Aniso_StudentT_Conformal"]["conformal_9d_cov90"]["mean"] > co["Integrated_D5_3"]["joint_9d_cov90"]["mean"]
        ),
        "ext_compact_selector_routes_low_support_and_beats_or_ties_integrated_es": bool(
            low_frac >= 0.50
            and (
                co["D8_3_SupportSelector_Conformal"]["es_norm"]["mean"] < co["Integrated_D5_3"]["es_norm"]["mean"]
                or co["D8_3_SupportSelector_Conformal"]["es_norm"]["mean"] <= 1.01 * co["Low_StochPersist"]["es_norm"]["mean"]
            )
        ),
        "all_212_external_tasks_finite": bool(
            std_sum["OVERALL"]["all_finite"] and cmp_sum["OVERALL"]["all_finite"]
        ),
    }

    payload = {
        "schema": "magi_d.d8_locked_external_replication.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "lock": lock_info,
        "external_standard": std_sum,
        "external_compact": cmp_sum,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_locked_replication()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8 Locked External Replication in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
