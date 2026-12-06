"""D8.5: Digital Twin System Audit (Observability, Synchronizability + Decoupling, Controllability).

Firewall Guarantee:
  Evaluates ONLY the 41 development records via `d2._load_cohort_records()` and the
  frozen controlled `H/on` 48-neuron SharedGraph ensemble (`d4_1_hon_ensemble.npz`).
  Never imports `batch3_data` or touches the 136 external records.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AnisotropicMacroCalibrator,
    CausalHuberDecomposer,
    CausalPCAChart,
    DecoupledFilterAssimilator,
    DistilledFunctionalEnsemble,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    NISAdaptiveAssimilator,
    compute_controllability_diagnostics,
    compute_observability_diagnostics,
    compute_synchronizability_diagnostics,
    extract_evoked_coupling_matrix,
    map_recording_distilled_prior,
)
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d4_1_2_variance_and_matched_ablation as d412  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_5_twin_system_audit_results.json"
OBS_FRACTIONS = (1.0, 0.75, 0.50, 0.25, 0.10)


def _eval_partial_observability_record(
    twin: MAGIDDigitalTwin,
    p: dict[str, Any],
    H: int,
    seed: int,
) -> dict[str, Any]:
    y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
    ts, te = p["test_start"], p["test_end"]
    u0 = max(ts, H)
    n_blocks = min(12, (te - (u0 + 1)) // H)
    C = twin.C
    rng = np.random.default_rng(seed)
    V = twin.V

    # Build targeted masks using channel PCA loading energy ||V[i, :]||_2^2
    pca_energy = np.sum(V * V, axis=1)
    order_pca = np.argsort(pca_energy)
    half_c = max(C // 2, 1)
    masks: dict[str, np.ndarray] = {}
    for frac in OBS_FRACTIONS:
        k = max(min(int(round(frac * C)), C), 1)
        m = np.zeros(C, dtype=bool)
        if k == C:
            m[:] = True
        else:
            m[rng.choice(C, size=k, replace=False)] = True
        masks[f"frac_{frac:.2f}"] = m

    m_drop_top = np.zeros(C, dtype=bool)
    m_drop_top[order_pca[:half_c]] = True
    masks["drop_top_50_pca"] = m_drop_top

    m_drop_bot = np.zeros(C, dtype=bool)
    m_drop_bot[order_pca[C - half_c :]] = True
    masks["drop_bottom_50_pca"] = m_drop_bot

    # Open-loop reference over identical blocks
    b_open = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    y_open_l, y_true_l = [], []
    for k in range(n_blocks):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        b_open, mom_o = twin.predict_block(b_open)
        y_open_l.append(mom_o["y_mean"])
        y_true_l.append(y_std[sl])
    y_open = np.concatenate(y_open_l, axis=0)
    y_true = np.concatenate(y_true_l, axis=0)
    x_true = p["chart"].project_std(y_true)
    x_open = p["chart"].project_std(y_open)
    open_macro_rmse = float(np.sqrt(np.mean((x_open - x_true) ** 2)))

    out = {"open_loop_rmse": float(np.sqrt(np.mean((y_open - y_true) ** 2))), "open_loop_macro_rmse": open_macro_rmse, "masks": {}}
    for mname, mask in masks.items():
        an_obs = compute_observability_diagnostics(twin, obs_channel_mask=mask, horizon_blocks=6)
        b_cur = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
        y_pred_l = []
        x_pred_l = []
        for k in range(n_blocks):
            sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
            b_cur, mom = twin.predict_block(b_cur)
            y_pred_l.append(mom["y_mean"])
            x_pred_l.append(p["chart"].project_std(mom["y_mean"]))
            b_cur, _ = twin.assimilate_block(b_cur, y_std[sl], obs_channel_mask=mask)
        y_pred = np.concatenate(y_pred_l, axis=0)
        x_pred = np.concatenate(x_pred_l, axis=0)

        obs_mse = float(np.mean((y_pred[:, mask] - y_true[:, mask]) ** 2))
        if np.any(~mask):
            hid_pred = y_pred[:, ~mask]
            hid_true = y_true[:, ~mask]
            hid_open = y_open[:, ~mask]
            hid_rmse = float(np.sqrt(np.mean((hid_pred - hid_true) ** 2)))
            hid_open_rmse = float(np.sqrt(np.mean((hid_open - hid_true) ** 2)))
            hid_tot = max(float(np.mean((hid_true - np.mean(hid_true, axis=0, keepdims=True)) ** 2)), 1e-12)
            hid_r2 = float(1.0 - np.mean((hid_pred - hid_true) ** 2) / hid_tot)
        else:
            hid_rmse, hid_open_rmse, hid_r2 = 0.0, 0.0, 1.0

        m_tot = max(float(np.mean((x_true - np.mean(x_true, axis=0, keepdims=True)) ** 2)), 1e-12)
        macro_rmse = float(np.sqrt(np.mean((x_pred - x_true) ** 2)))
        macro_r2 = float(1.0 - np.mean((x_pred - x_true) ** 2) / m_tot)

        out["masks"][mname] = {
            **an_obs,
            "observed_rmse": float(np.sqrt(obs_mse)),
            "hidden_rmse": hid_rmse,
            "hidden_open_loop_rmse": hid_open_rmse,
            "hidden_r2": hid_r2,
            "macro_rmse": macro_rmse,
            "macro_r2": macro_r2,
        }
    return out


def _eval_sync_and_decoupling_record(
    gen_base: IntegratedMAGIDGenerator,
    gen_aniso: IntegratedMAGIDGenerator,
    p: dict[str, Any],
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
    t_nis = NISAdaptiveAssimilator(MAGIDDigitalTwin(gen_aniso))
    t_dec = DecoupledFilterAssimilator(MAGIDDigitalTwin(gen_aniso), filter_base_twin=t_base)

    sync_diag = compute_synchronizability_diagnostics(t_aniso)

    b0 = t_base.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    ba0 = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    states = {"D8_0_Static": b0, "D8_2_Aniso_Static": ba0, "D8_2_NIS_Adaptive": ba0.copy(), "D8_5_Decoupled_NIS": ba0.copy()}
    engines = {"D8_0_Static": t_base, "D8_2_Aniso_Static": t_aniso, "D8_2_NIS_Adaptive": t_nis, "D8_5_Decoupled_NIS": t_dec}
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
                "q_macro_scale": float(info.get("q_macro_scale_used", info.get("q_scale_used", 1.0))),
                "q_ch_scale": float(info.get("q_ch_scale_used", 1.0)),
            })
            states[aname] = b_nxt

    blk_idx = np.flatnonzero(~obs_mask)
    after_rec0 = int(blk_idx[-1]) + 1
    after_rec1 = min(int(blk_idx[-1]) + 2, n_blocks - 1)
    rec_sl = slice(after_rec1, n_blocks)

    arms_out = {}
    for aname, rlist in rows.items():
        rr = rlist[rec_sl]
        br = [rlist[i] for i in blk_idx]
        nis_m_vals = [r["nis_macro"] for r in rr if np.isfinite(r["nis_macro"])]
        nis_c_vals = [r["nis_channel"] for r in rr if np.isfinite(r["nis_channel"])]
        # Empirical half-life after blackout ends
        steady_ref = float(np.mean([r["rmse"] for r in rr]))
        blk_peak = float(rlist[int(blk_idx[-1])]["rmse"])
        mid_thresh = 0.5 * (blk_peak + steady_ref)
        hl_emp = float(max(n_blocks - after_rec0, 1))
        for j, rk in enumerate(rlist[after_rec0:]):
            if rk["rmse"] <= mid_thresh:
                hl_emp = float(j)
                break
        arms_out[aname] = {
            "blackout_cov90": float(np.mean([r["cov90"] for r in br])),
            "blackout_rmse": float(np.mean([r["rmse"] for r in br])),
            "recovery_steady_rmse": steady_ref,
            "recovery_steady_cov90": float(np.mean([r["cov90"] for r in rr])),
            "recovery_steady_nis": float(np.mean(nis_m_vals)) if nis_m_vals else float("nan"),
            "recovery_steady_nis_ch": float(np.mean(nis_c_vals)) if nis_c_vals else float("nan"),
            "emp_resync_half_life_blocks": hl_emp,
            "mean_q_macro_scale": float(np.mean([r["q_macro_scale"] for r in rr])),
            "mean_q_ch_scale": float(np.mean([r["q_ch_scale"] for r in rr])),
        }

    return {"sync_diag": sync_diag, "arms": arms_out}


def run_part_c_controllability(seed: int) -> dict[str, Any]:
    ens = DistilledFunctionalEnsemble.load_npz(d412.DEFAULT_HON_ENSEMBLE_PATH)
    hon_data = np.load(d412.DEFAULT_HON_DATA_PATH, allow_pickle=False)
    hon_pulses = np.asarray(hon_data["hon_pulses"], dtype=np.int64)
    stim_hon = np.asarray(hon_data["stim_hon"], dtype=np.float64)
    y_hon_zero = np.asarray(hon_data["y_hon_zero"], dtype=np.float64)

    targets = sorted({int(r[0]) for r in hon_pulses})
    deg_score = np.sum(np.abs(np.mean(ens.G_coupling_members, axis=0))[:, targets], axis=1)
    top_nbrs = [int(i) for i in np.argsort(deg_score)[::-1] if int(i) not in targets]
    sub_idx = np.asarray(sorted((targets + top_nbrs)[:48]), dtype=np.int64)
    C_sub = int(sub_idx.size)
    y_zero_sub = (y_hon_zero[0] if y_hon_zero.ndim == 3 else y_hon_zero)[:, sub_idx]
    stim_sub = stim_hon[:, sub_idx]
    dt = float(ens.dt_distill)
    H = 6
    fit_end, cal_end = 150, 210

    chart = CausalPCAChart(dim=3).fit(y_zero_sub[:fit_end])
    y_std = chart.standardize(y_zero_sub)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)
    sub_names = [ens.neuron_names[int(i)] for i in sub_idx]
    N = ens.n_neurons
    A_full = np.zeros((N, N), dtype=bool)
    A_full[ens.edge_dst, ens.edge_src] = True
    np.fill_diagonal(A_full, False)
    A_sub = A_full[np.ix_(sub_idx, sub_idx)].copy()
    np.fill_diagonal(A_sub, False)
    g_norm = float(1.0 / max(float(np.median(chart.std_)), 1e-4))

    out = {}
    for ctrl in ("Intact", "Disjoint"):
        g = IntegratedMAGIDGenerator(
            macro_cov_scale_grid=(1.0,), anchor_budget_grid=(1.0,), res_budget_grid=(0.5,),
        ).fit(
            chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
            y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
            dt=dt, step_frames=H, seed=seed,
        )
        pr = map_recording_distilled_prior(sub_names, np.ones(C_sub, dtype=bool), ens, control_mode=ctrl, seed=seed)
        g.fit_evoked_operator(
            stim_sub[:fit_end], np.zeros_like(stim_sub[:fit_end]),
            stim_sub[fit_end:cal_end], np.zeros_like(stim_sub[fit_end:cal_end]),
            A_gap=A_sub, A_chem=A_sub, A_intact=A_sub,
            distilled_prior=pr, use_svi_epistemic=True, g_scale_override=g_norm,
        )
        assert g.evoked_bayes is not None
        g.evoked_bayes.W_members_ = [pr.W_edge_members_by_ch[i] * g.evoked_bayes.g_scale_ for i in range(C_sub)]
        tw = MAGIDDigitalTwin(g)
        B_mean, B_mems = extract_evoked_coupling_matrix(g)
        out[ctrl] = compute_controllability_diagnostics(
            tw, B_mean, horizon_blocks=6, top_k_list=(1, 3, 5, 10), B_stim_members=B_mems, seed=seed,
        )
    return out


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 development records, got {total_recs}")

    obs_by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}
    sync_by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}

    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            fs, fe, cs, ce = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"]
            dt = float(p["dt"])
            H = int(rec.get("H_step", d2.h6_core.H))
            yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]
            rec_seed = seed + idx

            integ_old = IntegratedMAGIDGenerator().fit(
                p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=dt, step_frames=H, seed=rec_seed,
            )
            integ_aniso = AnisotropicMacroCalibrator().calibrate_clone(
                integ_old, p["y_std"], p["x"], p["s"], p["o"], fit_end=fe, cal_end=ce, seed=rec_seed,
            )
            twin_aniso = MAGIDDigitalTwin(integ_aniso)

            obs_r = _eval_partial_observability_record(twin_aniso, p, H, rec_seed)
            sync_r = _eval_sync_and_decoupling_record(integ_old, integ_aniso, p, H)
            obs_by_cohort[cname].append(obs_r)
            sync_by_cohort[cname].append(sync_r)
            if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(items):
                d_dec = sync_r["arms"]["D8_5_Decoupled_NIS"]
                print(
                    f"[D8.5-Dev] {cname:21s} {idx+1:2d}/{len(items):2d} "
                    f"sr(F-KH)={sync_r['sync_diag']['spectral_radius_F_minus_KH']:.3f} "
                    f"Dec Cov90={d_dec['recovery_steady_cov90']:.2f} NIS={d_dec['recovery_steady_nis']:.2f}",
                    flush=True,
                )

    def _agg_obs(rows: list[dict[str, Any]]) -> dict[str, Any]:
        mnames = list(rows[0]["masks"].keys())
        mk_list = [k for k in rows[0]["masks"][mnames[0]].keys() if k != "observable"]
        return {
            "n_records": len(rows),
            "open_loop_rmse_mean": float(np.mean([r["open_loop_rmse"] for r in rows])),
            "open_loop_macro_rmse_mean": float(np.mean([r["open_loop_macro_rmse"] for r in rows])),
            "masks": {
                mn: {mk: float(np.mean([r["masks"][mn][mk] for r in rows])) for mk in mk_list}
                for mn in mnames
            },
        }

    def _agg_sync(rows: list[dict[str, Any]]) -> dict[str, Any]:
        s_keys = [k for k in rows[0]["sync_diag"].keys() if k != "is_contractive"]
        arms = list(rows[0]["arms"].keys())
        a_keys = list(rows[0]["arms"][arms[0]].keys())
        return {
            "n_records": len(rows),
            "all_contractive": bool(all(r["sync_diag"]["is_contractive"] for r in rows)),
            "sync_diag_mean": {sk: float(np.mean([r["sync_diag"][sk] for r in rows])) for sk in s_keys},
            "sync_diag_max_sr": float(np.max([r["sync_diag"]["spectral_radius_F_minus_KH"] for r in rows])),
            "arms": {
                ar: {ak: float(np.mean([r["arms"][ar][ak] for r in rows])) for ak in a_keys}
                for ar in arms
            },
        }

    all_obs = [r for v in obs_by_cohort.values() for r in v]
    all_sync = [r for v in sync_by_cohort.values() for r in v]
    obs_summary = {**{c: _agg_obs(v) for c, v in obs_by_cohort.items()}, "ALL_41": _agg_obs(all_obs)}
    sync_summary = {**{c: _agg_sync(v) for c, v in sync_by_cohort.items()}, "ALL_41": _agg_sync(all_sync)}

    part_c = run_part_c_controllability(seed=seed)
    print(f"[D8.5-Ctrl] Intact orth_leak={part_c['Intact']['orth_leakage_fraction']:.3f} steer_cos={part_c['Intact']['epistemic_steering']['mean_cos_align']:.3f}", flush=True)

    oa = obs_summary["ALL_41"]["masks"]
    ld_seq = [oa[f"frac_{f:.2f}"]["logdet_Wo_x"] for f in OBS_FRACTIONS]
    sa = sync_summary["ALL_41"]["arms"]
    sv = sync_summary["HF_Venkatachalam2024"]["arms"]
    ci = part_c["Intact"]
    cd = part_c["Disjoint"]

    gates = {
        "observability_monotonic_in_fraction": bool(
            all(ld_seq[i] > ld_seq[i + 1] for i in range(len(ld_seq) - 1))
            and oa["frac_0.25"]["hidden_rmse"] < oa["frac_0.25"]["hidden_open_loop_rmse"]
        ),
        "targeted_top_pca_masking_degrades_more_than_bottom": bool(
            oa["drop_bottom_50_pca"]["trace_Wo_x"] > oa["drop_top_50_pca"]["trace_Wo_x"]
            and oa["drop_bottom_50_pca"]["macro_rmse"] < oa["drop_top_50_pca"]["macro_rmse"]
        ),
        "closed_loop_riccati_contractive": bool(
            sync_summary["ALL_41"]["all_contractive"]
            and sync_summary["ALL_41"]["sync_diag_max_sr"] < 1.0
            and sync_summary["ALL_41"]["sync_diag_mean"]["resync_half_life_s"] < 60.0
        ),
        "decoupled_nis_fixes_cov90_and_nis_without_rmse_loss": bool(
            sa["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] > sa["D8_2_Aniso_Static"]["recovery_steady_cov90"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] > sa["D8_2_NIS_Adaptive"]["recovery_steady_cov90"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] >= sa["D8_0_Static"]["recovery_steady_cov90"] - 0.01
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_nis"] < sa["D8_2_Aniso_Static"]["recovery_steady_nis"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_nis"] < sa["D8_0_Static"]["recovery_steady_nis"]
            and sv["D8_5_Decoupled_NIS"]["recovery_steady_cov90"] > sv["D8_2_Aniso_Static"]["recovery_steady_cov90"]
            and sa["D8_5_Decoupled_NIS"]["recovery_steady_rmse"] <= 1.01 * sa["D8_0_Static"]["recovery_steady_rmse"]
        ),
        "controllability_greedy_beats_random_and_shows_orth_leak": bool(
            all(row["greedy_logdet_Wc"] > row["random_mean_logdet_Wc"] for row in ci["driver_curve"].values())
            and 0.10 <= ci["orth_leakage_fraction"] <= 0.99
        ),
        "intact_epistemic_steering_beats_disjoint": bool(
            ci["epistemic_steering"] is not None
            and cd["epistemic_steering"] is not None
            and ci["epistemic_steering"]["mean_cos_align"] > cd["epistemic_steering"]["mean_cos_align"]
        ),
    }

    payload = {
        "schema": "magi_d.d8_5_twin_system_audit.v1",
        "firewall": "strict_dev_41_plus_controlled_hon",
        "elapsed_s": float(time.perf_counter() - t0),
        "observability": obs_summary,
        "synchronizability": sync_summary,
        "controllability": part_c,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8.5 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
