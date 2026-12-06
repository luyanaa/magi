"""Consolidation Batch 2 (D5.3): Unified 6-equation IntegratedMAGIDGenerator benchmark."""
from __future__ import annotations

import argparse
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
for p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    AutonomousRealizationGenerator,
    CausalHuberDecomposer,
    CausalPCAChart,
    DistilledFunctionalEnsemble,
    FunctionalGraphDecoder,
    FunctionalVarianceCalibrator,
    IntegratedMAGIDGenerator,
    LowRankDynamicalResidual,
    OrthogonalStatefulDecoder,
    causal_lag_basis,
    evaluate_path_calibration,
    load_anatomical_connectome,
    map_recording_connectome,
    map_recording_distilled_prior,
    estimate_positive_self_scale,
)
from decoder.autonomous_realization import _norm_es
from decoder.functional_graph import _reporter_filter_basis
import d0_spontaneous_world as d0s
import d2_orthogonal_coupled_residual as d2
import d3_functional_graph_decoder as d3b
import d4_bayesian_distillation as d4b
import d4_1_2_variance_and_matched_ablation as d412
import d5_1_2_baselines_and_calibration as d512
from d5_path_scoring import sampled_origin_scores

DEFAULT_SPONT_OUT = ROUND_DIR / "d5_3_spont_results.json"
DEFAULT_EVOKED_REAL_OUT = ROUND_DIR / "d5_3_evoked_real_results.json"
DEFAULT_EVOKED_HON_OUT = ROUND_DIR / "d5_3_evoked_hon_results.json"
DEFAULT_OUT_PATH = ROUND_DIR / "d5_3_results.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.consolidation_d5_3.v1",
        "spont_arms": ["Legacy_D5B", "Integrated_MAGI_D"],
        "spont_ablations": ["no_xi", "no_zeta", "no_e", "no_nu"],
        "w46_mc_draws": 64,
        "freerun_mc_draws": 32,
        "evoked_real_cohort": "RawRandi_top26_fold2",
        "evoked_real_mc_draws": 32,
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _roll_integrated_batched(
    gen: IntegratedMAGIDGenerator,
    origins: np.ndarray,
    n_macro_steps: int,
    n_draws: int,
    y_std: np.ndarray,
    x: np.ndarray,
    s_fast: np.ndarray,
    o_slow: np.ndarray,
    ablate: str | None = None,
    seed: int = 20261206,
) -> tuple[np.ndarray, dict[str, float]]:
    N_u = origins.size
    H = gen.step_frames_
    C = gen.C_
    st_list = [gen.initial_state_at(int(u), y_std[: u + 1], x[: u + 1], s_fast[: u + 1], o_slow[: u + 1]) for u in origins]
    st_batch = IntegratedMAGIDGenerator._stack_batch_states(st_list, n_draws)
    res = gen.rollout_simulate(
        st_batch,
        n_macro_steps=int(n_macro_steps),
        num_samples=n_draws * N_u,
        rng=np.random.default_rng(seed),
        stochastic=True,
        return_components=True,
        ablate=ablate,
    )
    arr = res["y"].reshape(n_draws, N_u, int(n_macro_steps) * H, C)
    return arr, res["budget"]


def _eval_spont_record(
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    cohort: str,
    seed: int,
    w46_mc: int = 64,
    fr_mc: int = 32,
) -> dict[str, Any]:
    p = d2._prepare_record(rec, fold_spec)
    fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
    dt = float(p["dt"])
    H = int(rec.get("H_step", d2.h6_core.H))
    yf, yc = p["y_std"][fs:fe], p["y_std"][cs:ce]

    leg = AutonomousRealizationGenerator().fit(
        p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )
    integ = IntegratedMAGIDGenerator().fit(
        p["chart"], yf, p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
        yc, p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
        dt=dt, step_frames=H, seed=seed,
    )

    cands = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
    stride = max(1, int(np.ceil(cands.size / 8.0))) if cands.size else 1
    origins = cands[::stride][:8]
    w46_offsets = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_local = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    y_chunks = np.stack([p["y_std"][u + w46_offsets] for u in origins], axis=0)
    y_w46_true = y_chunks.reshape(-1, p["y_std"].shape[1])

    def _score_w46(bat: np.ndarray) -> dict[str, Any]:
        w46_chunks = np.transpose(bat[:, :, w46_local, :], (1, 0, 2, 3))
        cat = bat[:, :, w46_local, :].reshape(w46_mc, -1, p["y_std"].shape[1])
        mean_p = np.mean(cat, axis=0)
        mse = float(np.mean((mean_p - y_w46_true) ** 2))
        tot = float(np.mean((y_w46_true - np.mean(y_w46_true, axis=0, keepdims=True)) ** 2))
        es = _norm_es(cat, y_w46_true)
        f_rows = list(sampled_origin_scores(
            bat, p["y_std"], origins,
            lambda samples, truth: d512._eval_full(samples, truth, acf_max_lag=10),
        ))
        f_avg = d512._avg_rows(f_rows)
        cal = evaluate_path_calibration(cat, y_w46_true, chart=p["chart"], w46_chunks=w46_chunks, y_chunks=y_chunks)
        for metric in ("lag1_cov_mse", "lag5_cov_mse"):
            cal[metric] = f_avg[metric]
        return {
            "mse": mse,
            "r2": float(1.0 - mse / max(tot, 1e-12)),
            "es_norm": es,
            "corr_mse": f_avg["corr_mse"],
            "acf_mse": f_avg["acf_mse"],
            "std_ratio": f_avg["std_ratio"],
            "var_drift_ratio": f_avg["var_drift_ratio"],
            **cal,
        }

    # Legacy D5-B
    st_leg = [leg.initial_state_at(int(u), p["y_std"][: u + 1], p["x"][: u + 1], p["s"][: u + 1], p["o"][: u + 1]) for u in origins]
    bat_leg, _ = leg.rollout_simulate(
        d512._stack_states(st_leg, w46_mc), 6, num_samples=w46_mc * origins.size,
        rng=np.random.default_rng(seed + 10), stochastic=True, substep_bridge=True, low_rank_anchor=False,
    )
    bat_leg = bat_leg.reshape(w46_mc, origins.size, 6 * H, p["y_std"].shape[1])

    # Integrated full & ablations
    bat_int, budget_w46 = _roll_integrated_batched(integ, origins, 6, w46_mc, p["y_std"], p["x"], p["s"], p["o"], seed=seed + 20)
    w46_arms = {
        "Legacy_D5B": _score_w46(bat_leg),
        "Integrated_MAGI_D": _score_w46(bat_int),
    }
    ablation_budgets = {}
    for ab in ("no_xi", "no_zeta", "no_e", "no_nu"):
        bat_ab, bud_ab = _roll_integrated_batched(integ, origins, 6, w46_mc, p["y_std"], p["x"], p["s"], p["o"], ablate=ab, seed=seed + 20)
        w46_arms[f"Ablate_{ab}"] = _score_w46(bat_ab)
        ablation_budgets[ab] = bud_ab

    # 180s free-run
    u_fr = np.array([max(ts, H)], dtype=np.int64)
    n_steps_fr = max(2, int(round(180.0 / (float(H) * dt))))
    T_avail = min(te - (int(u_fr[0]) + 1), n_steps_fr * H)
    y_true_fr = p["y_std"][int(u_fr[0]) + 1 : int(u_fr[0]) + 1 + T_avail]

    st_fr_l = leg.initial_state_at(int(u_fr[0]), p["y_std"][: u_fr[0] + 1], p["x"][: u_fr[0] + 1], p["s"][: u_fr[0] + 1], p["o"][: u_fr[0] + 1])
    y_fr_l, _ = leg.rollout_simulate(st_fr_l, n_steps_fr, num_samples=fr_mc, rng=np.random.default_rng(seed + 51), stochastic=True, substep_bridge=True)
    y_fr_i, bud_fr = _roll_integrated_batched(integ, u_fr, n_steps_fr, fr_mc, p["y_std"], p["x"], p["s"], p["o"], seed=seed + 52)
    y_fr_i = y_fr_i[:, 0, :, :]

    def _score_fr(arr: np.ndarray) -> dict[str, Any]:
        sc = d512._eval_full(arr[:, :T_avail, :], y_true_fr, acf_max_lag=10)
        half_f = max(arr.shape[1] // 2, 1)
        e_v = float(np.mean(np.var(arr[:, :half_f, :], axis=1)))
        l_v = float(np.mean(np.var(arr[:, half_f:, :], axis=1)))
        sc["full_var_drift_ratio"] = float(l_v / max(e_v, 1e-8))
        sc["full_finite"] = bool(np.isfinite(arr).all())
        return sc

    return {
        "record_id": str(rec["record_id"]),
        "cohort": cohort,
        "calibrated_params": {
            "macro_cov_scale": float(integ.macro_cov_scale_),
            "anchor_budget_scale": float(integ.anchor_budget_scale_),
            "res_budget_scale": float(integ.res_budget_scale_),
        },
        "budget_w46": budget_w46,
        "budget_180s": bud_fr,
        "w46": w46_arms,
        "free_run_180s": {"Legacy_D5B": _score_fr(y_fr_l), "Integrated_MAGI_D": _score_fr(y_fr_i)},
    }


def run_spont_track(output_path: Path = DEFAULT_SPONT_OUT, seed: int = 20261206) -> dict[str, Any]:
    # 1. Exact zero-u invariance test on D0-spontaneous synthetic world + 60s/180s check
    cfg = d0s.SpontaneousWorldConfig(T=1600)
    theta = d0s.sample_theta(np.random.default_rng(seed), cfg, epistemic_scale=1.0)
    out = d0s.simulate_trajectory(theta, cfg, process_seed=seed + 777)
    y = out["y"]
    fit_end, cal_end = int(0.50 * cfg.T), int(0.75 * cfg.T)
    chart = CausalPCAChart(dim=cfg.d).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
    s_f, o_s = huber.transform(x)
    H = cfg.macro_step_frames

    integ_sim = IntegratedMAGIDGenerator().fit(
        chart, y_std[:fit_end], x[:fit_end], s_f[:fit_end], o_s[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s_f[fit_end:cal_end], o_s[fit_end:cal_end],
        dt=cfg.dt, step_frames=H, seed=seed,
    )
    st_chk = integ_sim.initial_state_at(cal_end, y_std[: cal_end + 1], x[: cal_end + 1], s_f[: cal_end + 1], o_s[: cal_end + 1])
    y_before, _ = integ_sim.rollout_simulate(st_chk, 12, num_samples=16, rng=np.random.default_rng(seed), stochastic=True)
    A_dum = np.eye(y_std.shape[1], dtype=bool)
    np.fill_diagonal(A_dum, False)
    u_dum = np.zeros_like(y_std)
    u_dum[20:24, 0] = 2.0
    integ_sim.fit_evoked_operator(
        u_dum[:fit_end], np.zeros((fit_end, y_std.shape[1])),
        u_dum[fit_end:cal_end], np.zeros((cal_end - fit_end, y_std.shape[1])),
        A_dum, A_dum, A_dum,
    )
    y_after_zero, _ = integ_sim.rollout_simulate(
        st_chk, 12, num_samples=16, rng=np.random.default_rng(seed), stochastic=True, u_seq=np.zeros((12 * H, y_std.shape[1]))
    )
    zero_u_diff = float(np.max(np.abs(y_after_zero - y_before)))

    # 2. All 41 real records
    cohorts = d2._load_cohort_records()
    by_cohort: dict[str, list[dict[str, Any]]] = {k: [] for k in cohorts}
    all_rows: list[dict[str, Any]] = []
    for c_i, (cname, entries) in enumerate(cohorts.items()):
        for idx, entry in enumerate(entries):
            row = _eval_spont_record(entry["record"], entry["fold_spec"], cname, seed=seed + 100 * c_i + idx)
            by_cohort[cname].append(row)
            all_rows.append(row)
            if idx == 0 or (idx + 1) % 7 == 0 or idx + 1 == len(entries):
                l_w = row["w46"]["Legacy_D5B"]
                i_w = row["w46"]["Integrated_MAGI_D"]
                print(
                    f"[D5.3-spont] {cname:21s} {idx+1:2d}/{len(entries):2d} "
                    f"Leg(ES={l_w['es_norm']:.3f},StdR={l_w['std_ratio']:.2f},J9D={l_w['joint_9d_cov90']:.2f}) -> "
                    f"Int(ES={i_w['es_norm']:.3f},StdR={i_w['std_ratio']:.2f},J9D={i_w['joint_9d_cov90']:.2f},rb={row['calibrated_params']['res_budget_scale']})",
                    flush=True,
                )

    def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_records": len(rows), "w46": {}, "free_run_180s": {}, "budget_w46": {}, "calibrated_params": {}}
        for arm in rows[0]["w46"]:
            out["w46"][arm] = {
                k: {"mean": float(np.mean([r["w46"][arm][k] for r in rows])), "median": float(np.median([r["w46"][arm][k] for r in rows]))}
                for k, v in rows[0]["w46"][arm].items()
                if isinstance(v, (int, float))
            }
        for arm in rows[0]["free_run_180s"]:
            d_a: dict[str, Any] = {}
            for k, v in rows[0]["free_run_180s"][arm].items():
                if isinstance(v, bool):
                    d_a[k] = bool(all(r["free_run_180s"][arm][k] for r in rows))
                elif isinstance(v, (int, float)):
                    d_a[k] = {"mean": float(np.mean([r["free_run_180s"][arm][k] for r in rows])), "median": float(np.median([r["free_run_180s"][arm][k] for r in rows]))}
            out["free_run_180s"][arm] = d_a
        out["budget_w46"] = {
            k: float(np.mean([r["budget_w46"][k] for r in rows])) for k in rows[0]["budget_w46"]
        }
        out["calibrated_params"] = {
            k: {"mean": float(np.mean([r["calibrated_params"][k] for r in rows])), "median": float(np.median([r["calibrated_params"][k] for r in rows]))}
            for k in rows[0]["calibrated_params"]
        }
        return out

    summary = {cname: _agg(rows) for cname, rows in by_cohort.items()}
    summary["ALL_41"] = _agg(all_rows)
    payload = {
        "schema": "magi_d.consolidation_d5_3_spont.v2",
        "zero_u_max_abs_diff": zero_u_diff,
        "summary": summary,
        "records": by_cohort,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_evoked_real_track(output_path: Path = DEFAULT_EVOKED_REAL_OUT, seed: int = 20261206) -> dict[str, Any]:
    import h6_c15_long_cohort_batch1_card as h6_c15

    ens = DistilledFunctionalEnsemble.load_npz(d4b.DEFAULT_TEACHER_ENSEMBLE_PATH)
    connectome = load_anatomical_connectome()
    cands = h6_c15.list_raw_randi_candidates(stratum="top26")
    records_out: list[dict[str, Any]] = []
    M_ev = 32

    for idx, entry in enumerate(cands):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="valid_pulse")
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        p = d2._prepare_record(rec, fold_spec)
        fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
        dt = float(p["dt"])
        H = int(rec.get("H_step", d2.h6_core.H))
        u_seq, events = d3b._extract_randi_stimulus_matrix(rec, entry)
        lp = Path(entry["gcamp_path"]).with_name(f"{entry['sample_id']}_labels.txt")
        raw_labels = lp.read_text(encoding="utf-8").splitlines() if lp.is_file() else []
        A_gap_r, A_chem_r, A_intact_r, uniq_mask = map_recording_connectome(raw_labels, rec["kept_channel_mask"], connectome)
        prior_int = map_recording_distilled_prior(raw_labels, rec["kept_channel_mask"], ens, control_mode="Intact", seed=seed + idx)

        eval_len = min(10, H)
        test_events = [(j, st) for j, st in events if ts + 4 <= st and st + 1 + eval_len <= te]
        iso_events = [
            (j, st)
            for ie, (j, st) in enumerate(test_events)
            if all(ie == io or abs(st - st_o) >= 12 for io, (_, st_o) in enumerate(test_events))
        ]
        used_events = iso_events if len(iso_events) >= 2 else test_events
        if not used_events:
            continue

        # Fit two unified generators sharing exact spontaneous backbone
        gen_sh = IntegratedMAGIDGenerator().fit(
            p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
            p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
            dt=dt, step_frames=H, seed=seed + idx,
        )
        assert gen_sh.decoder is not None
        base_fit, _ = gen_sh.decoder.predict_mean_sequence(p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], dt=dt)
        base_cal, _ = gen_sh.decoder.predict_mean_sequence(
            p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt, s_prev_init=p["s"][cs - 1]
        )
        res_fit = p["y_std"][fs:fe] - base_fit
        res_cal = p["y_std"][cs:ce] - base_cal
        decay_ch = gen_sh.decoder.stateful.decay_per_channel_
        obs_floor = float(np.mean(np.var(res_fit, axis=0))) + 1e-4

        d3_zero = FunctionalGraphDecoder(mode="zero_graph").fit(
            u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt, decay_per_channel=decay_ch
        )
        W_self_real = d3_zero.theta_self_shared_[None, :] + d3_zero.W_self_delta_
        g_scale_rec = estimate_positive_self_scale(
            W_self_real, np.mean(prior_int.W_self_members, axis=2), np.any(u_seq[fs:fe] != 0.0, axis=0) & uniq_mask
        )
        gen_sh.fit_evoked_operator(u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, A_gap_r, A_chem_r, A_intact_r)

        # Standalone deterministic D2-A + D3-B reference (D3B_DetRef)
        base_full = d3b._open_loop_pulse_base_predictions(
            gen_sh.decoder, p["chart"], p["y_std"], p["x"], p["s"], p["o"], dt,
            used_events, test_start=ts, test_end=te, eval_len=eval_len,
        )
        psi_cal = causal_lag_basis(u_seq[cs:ce], dt=dt, psi0=causal_lag_basis(u_seq[fs:fe], dt=dt)[-1])
        delta_d3b = gen_sh.evoked_shared.predict_delta(u_seq[ts:te], dt=dt, decay_per_channel=decay_ch, psi0=psi_cal[-1])

        # Also fit Bayesian SVI epistemic extension onto same spontaneous backbone (copy weights cleanly)
        gen_epi = IntegratedMAGIDGenerator().fit(
            p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
            p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
            dt=dt, step_frames=H, seed=seed + idx,
        )
        gen_epi.fit_evoked_operator(
            u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, A_gap_r, A_chem_r, A_intact_r,
            distilled_prior=prior_int, use_svi_epistemic=True, g_scale_override=g_scale_rec,
        )

        # Evaluate autonomous pulse rollouts on test window (per pulse origin t0 - 4, zero future y!)
        n_roll_p = int(np.ceil(float(eval_len + 5) / float(H)))
        T_sub = n_roll_p * H
        arm_preds = {
            "Integrated_NoOpto": np.repeat(base_full[ts:te][None, :, :], M_ev, axis=0),
            "D3B_DetRef": (base_full[ts:te] + delta_d3b)[None, :, :],
            "Integrated_SharedGraph": np.repeat(base_full[ts:te][None, :, :], M_ev, axis=0),
            "Integrated_SharedPlusD4Epi": np.repeat(base_full[ts:te][None, :, :], M_ev, axis=0),
        }
        # Fill causal pulse window slices from autonomous stochastic draws starting at u0 = t0 - 4
        for pe_i, (j_tgt, st_abs) in enumerate(used_events):
            u0 = max(st_abs - 4, H)
            win_end = min(st_abs + 1 + eval_len, te)
            loc_start = max(u0 + 1 - ts, 0)
            loc_end = win_end - ts
            k_len = win_end - (u0 + 1)
            if k_len <= 0 or k_len > T_sub or loc_start >= loc_end:
                continue
            st_p = gen_sh.initial_state_at(
                u0, p["y_std"][: u0 + 1], p["x"][: u0 + 1], p["s"][: u0 + 1], p["o"][: u0 + 1], u_prefix=u_seq[: u0 + 1]
            )
            u_slice = u_seq[u0 + 1 : u0 + 1 + T_sub]
            y_no, _ = gen_sh.rollout_simulate(st_p, n_roll_p, num_samples=M_ev, rng=np.random.default_rng(seed + 100 * pe_i), stochastic=True, u_seq=None)
            y_sh, _ = gen_sh.rollout_simulate(st_p, n_roll_p, num_samples=M_ev, rng=np.random.default_rng(seed + 100 * pe_i), stochastic=True, u_seq=u_slice)
            y_ep, _ = gen_epi.rollout_simulate(st_p, n_roll_p, num_samples=M_ev, rng=np.random.default_rng(seed + 100 * pe_i), stochastic=True, u_seq=u_slice)

            sl_dest = slice(max(ts, u0 + 1) - ts, win_end - ts)
            off_src = max(ts, u0 + 1) - (u0 + 1)
            src_sl = slice(off_src, off_src + (sl_dest.stop - sl_dest.start))
            arm_preds["Integrated_NoOpto"][:, sl_dest, :] = y_no[:, src_sl, :]
            arm_preds["Integrated_SharedGraph"][:, sl_dest, :] = y_sh[:, src_sl, :]
            arm_preds["Integrated_SharedPlusD4Epi"][:, sl_dest, :] = y_ep[:, src_sl, :]

        test_pulses_local = [([j], st - ts) for j, st in used_events]
        arms_res = {
            ak: d4b._eval_ensemble_pulse_windows(ap, p["y_std"][ts:te][None, :, :], test_pulses_local, A_intact_r, obs_floor, eval_len=eval_len)
            for ak, ap in arm_preds.items()
        }

        # 180s Pulsed Autonomous Free-Run from test_start (with real optogenetic inputs u_seq[ts:])
        u_fr = max(ts, H)
        n_steps_fr = max(2, int(round(180.0 / (float(H) * dt))))
        T_av = min(te - (u_fr + 1), n_steps_fr * H)
        st_fr = gen_sh.initial_state_at(
            u_fr, p["y_std"][: u_fr + 1], p["x"][: u_fr + 1], p["s"][: u_fr + 1], p["o"][: u_fr + 1], u_prefix=u_seq[: u_fr + 1]
        )
        u_fr_seq = u_seq[u_fr + 1 : u_fr + 1 + n_steps_fr * H]
        if u_fr_seq.shape[0] < n_steps_fr * H:
            pad = np.zeros((n_steps_fr * H - u_fr_seq.shape[0], u_fr_seq.shape[1]), dtype=np.float64)
            u_fr_seq = np.concatenate([u_fr_seq, pad], axis=0)
        y_fr_p, _ = gen_sh.rollout_simulate(st_fr, n_steps_fr, num_samples=16, rng=np.random.default_rng(seed + 900 + idx), stochastic=True, u_seq=u_fr_seq)
        sc_fr = d512._eval_full(y_fr_p[:, :T_av, :], p["y_std"][u_fr + 1 : u_fr + 1 + T_av], acf_max_lag=10)
        half_f = max(y_fr_p.shape[1] // 2, 1)
        sc_fr["full_var_drift_ratio"] = float(np.mean(np.var(y_fr_p[:, half_f:, :], axis=1)) / max(float(np.mean(np.var(y_fr_p[:, :half_f, :], axis=1))), 1e-8))
        sc_fr["full_finite"] = bool(np.isfinite(y_fr_p).all())

        records_out.append({"record_id": str(rec["record_id"]), "arms": arms_res, "pulsed_freerun_180s": sc_fr})
        if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(cands):
            print(
                f"[D5.3-evoked-real] {idx+1:2d}/{len(cands):2d} sid={entry['sample_id']:3s} "
                f"NoOpto(d={arms_res['Integrated_NoOpto']['direct_mse']:.3f},h1={arms_res['Integrated_NoOpto']['hop1_mse']:.3f}) -> "
                f"IntSh(d={arms_res['Integrated_SharedGraph']['direct_mse']:.3f},h1={arms_res['Integrated_SharedGraph']['hop1_mse']:.3f},ES={arms_res['Integrated_SharedGraph']['hop1_es']:.3f}) "
                f"180s_VDR={sc_fr['full_var_drift_ratio']:.3f}",
                flush=True,
            )

    agg_arms = {}
    for ak in records_out[0]["arms"]:
        agg_arms[ak] = {
            mk: float(np.mean([r["arms"][ak][mk] for r in records_out if r["arms"][ak][mk] is not None]))
            for mk in ("direct_mse", "hop1_mse", "offtarget_mse", "hop1_kernel_corr", "target_over_off", "hop1_nll", "hop1_es", "epistemic_90_coverage")
        }
    fr_sum = {
        "all_finite": bool(all(r["pulsed_freerun_180s"]["full_finite"] for r in records_out)),
        "n_records": len(records_out),
        "std_ratio_median": float(np.median([r["pulsed_freerun_180s"]["std_ratio"] for r in records_out])),
        "vdr_median": float(np.median([r["pulsed_freerun_180s"]["full_var_drift_ratio"] for r in records_out])),
        "excess_extreme_mean": float(np.mean([r["pulsed_freerun_180s"]["excess_extreme_rate"] for r in records_out])),
    }
    payload = {
        "schema": "magi_d.consolidation_d5_3_evoked_real.v1",
        "n_records": len(records_out),
        "summary": agg_arms,
        "pulsed_freerun_180s": fr_sum,
        "records": records_out,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_evoked_hon_track(output_path: Path = DEFAULT_EVOKED_HON_OUT, seed: int = 20261206) -> dict[str, Any]:
    ens_on = DistilledFunctionalEnsemble.load_npz(d412.DEFAULT_HON_ENSEMBLE_PATH)
    hon_data = np.load(d412.DEFAULT_HON_DATA_PATH, allow_pickle=False)

    N = ens_on.n_neurons
    dt = float(ens_on.dt_distill)
    tau_ca = float(ens_on.tau_ca_canon)
    decay_val = float(np.exp(-dt / tau_ca))
    decay_vec = np.full(N, decay_val, dtype=np.float64)
    one_minus = 1.0 - decay_val

    A_intact = np.zeros((N, N), dtype=bool)
    A_intact[ens_on.edge_dst, ens_on.edge_src] = True
    np.fill_diagonal(A_intact, False)
    prior_on = map_recording_distilled_prior(ens_on.neuron_names, np.ones(N, dtype=bool), ens_on, control_mode="Intact", seed=seed)

    stim_hon = np.asarray(hon_data["stim_hon"], dtype=np.float64)
    hon_pulses = [(int(r[0]), int(r[1])) for r in np.asarray(hon_data["hon_pulses"], dtype=np.int64)]
    y_hon_zero = np.asarray(hon_data["y_hon_zero"], dtype=np.float64)
    y_hon_det = np.asarray(hon_data["y_hon_det"], dtype=np.float64)
    y_hon_nested = np.asarray(hon_data["y_hon_nested"], dtype=np.float64)
    dy_det = y_hon_det - y_hon_zero
    dy_nested = y_hon_nested - y_hon_zero[:, None, :, :]
    dyn_res = y_hon_nested - y_hon_det[:, None, :, :]

    split_t = 198
    T_hon = stim_hon.shape[0]
    psi_all = causal_lag_basis(stim_hon, dt=dt, tau_bins_s=ens_on.tau_bins_s)

    # Pre-reporter K_c[u] injection computed cleanly on teacher ensemble, integrated via r_{t+1} = decay*r_t + (1-decay)*a_u[m,t]
    W_self_m = np.transpose(ens_on.W_self_members, (0, 2, 1))  # (M, B, N)
    a_u = np.zeros((8, T_hon, N), dtype=np.float64)
    for m in range(8):
        a_u[m] += np.einsum("tcb,bc->tc", psi_all, W_self_m[m])
        for i in range(N):
            nbrs = np.flatnonzero(A_intact[i])
            if nbrs.size > 0 and prior_on.W_edge_members_by_ch[i].size > 0:
                X_i = psi_all[:, nbrs, :].reshape(T_hon, -1)
                a_u[m, :, i] += X_i @ prior_on.W_edge_members_by_ch[i][:, m]

    r_evoked = np.zeros((8, T_hon, N), dtype=np.float64)
    r_c = np.zeros((8, N), dtype=np.float64)
    for t in range(T_hon):
        r_c = decay_val * r_c + one_minus * a_u[:, t, :]
        r_evoked[:, t, :] = r_c

    direct_m = np.zeros((T_hon, N), dtype=bool)
    hop1_m = np.zeros((T_hon, N), dtype=bool)
    for tgt, t0 in hon_pulses:
        sl = slice(t0 + 1, min(t0 + 11, T_hon))
        direct_m[sl, tgt] = True
        nbrs = np.flatnonzero(A_intact[:, tgt])
        nbrs = nbrs[nbrs != tgt]
        if nbrs.size > 0:
            hop1_m[sl, nbrs] = True

    cal = FunctionalVarianceCalibrator().fit(
        r_evoked[:, :split_t, :], dy_det[:, :split_t, :], stim_hon[:split_t], hop1_m[:split_t], dt=dt, direct_mask=direct_m[:split_t]
    )
    r_cal = cal.apply_ensemble(r_evoked, stim_hon, dt=dt, direct_and_1hop_mask=(direct_m | hop1_m))
    lr_dyn = LowRankDynamicalResidual(rank=16).fit(dyn_res[:, :, :split_t, :])
    dyn_s = lr_dyn.sample(8, 4, T_hon, rng=np.random.default_rng(seed + 77))

    test_sl = slice(split_t, T_hon)
    test_pulses = [([tgt], t0 - split_t) for tgt, t0 in hon_pulses if t0 >= split_t]
    pred_noopto = dyn_s[:, :, test_sl, :].reshape(32, -1, N)
    pred_unified = (r_cal[:, None, test_sl, :] + dyn_s[:, :, test_sl, :]).reshape(32, -1, N)
    true_te_flat = dy_nested[:, :, test_sl, :].reshape(32, -1, N)

    w_noopto = d4b._eval_ensemble_pulse_windows(pred_noopto, true_te_flat, test_pulses, A_intact, obs_var_floor=1e-4)
    w_unified = d4b._eval_ensemble_pulse_windows(pred_unified, true_te_flat, test_pulses, A_intact, obs_var_floor=1e-4)
    supp_1hop = d412._mask_anova_and_metrics(
        (r_cal[:, None, test_sl, :] + dyn_s[:, :, test_sl, :]), dy_nested[:, :, test_sl, :], hop1_m[test_sl], obs_floor=1e-4
    )

    payload = {
        "schema": "magi_d.consolidation_d5_3_evoked_hon.v1",
        "Integrated_NoOpto": w_noopto,
        "Integrated_H_on_Unified": w_unified,
        "active_1hop_variance": supp_1hop,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def merge_and_gate(
    spont_path: Path = DEFAULT_SPONT_OUT,
    evoked_real_path: Path = DEFAULT_EVOKED_REAL_OUT,
    evoked_hon_path: Path = DEFAULT_EVOKED_HON_OUT,
    output_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    proto = frozen_protocol_descriptor()
    sp = json.loads(spont_path.read_text(encoding="utf-8"))
    if sp["schema"] != "magi_d.consolidation_d5_3_spont.v2":
        raise ValueError("Recompute D5.3 spontaneous scores with origin alignment before merging")
    er = json.loads(evoked_real_path.read_text(encoding="utf-8"))
    eh = json.loads(evoked_hon_path.read_text(encoding="utf-8"))

    all41 = sp["summary"]["ALL_41"]
    venk = sp["summary"]["HF_Venkatachalam2024"]
    rr = sp["summary"]["RawRandi_clean14"]

    leg_w = all41["w46"]["Legacy_D5B"]
    int_w = all41["w46"]["Integrated_MAGI_D"]
    int_fr = all41["free_run_180s"]["Integrated_MAGI_D"]

    sh = er["summary"]["Integrated_SharedGraph"]
    noo = er["summary"]["Integrated_NoOpto"]
    eh_u = eh["Integrated_H_on_Unified"]
    eh_n = eh["Integrated_NoOpto"]
    eh_v = eh["active_1hop_variance"]

    gates = {
        "spont_zero_u_exact_invariance": bool(sp["zero_u_max_abs_diff"] == 0.0),
        "spont_subspace_orthogonality": bool(all41["budget_w46"]["macro_orthogonality_leak"] < 1e-10),
        "spont_cross_term_bounded": bool(all41["budget_w46"]["mc_cross_term_frac"] < 0.15),
        "spont_venkat_std_ratio_fixed": bool(
            abs(venk["w46"]["Integrated_MAGI_D"]["std_ratio"]["mean"] - 1.0)
            < abs(venk["w46"]["Legacy_D5B"]["std_ratio"]["mean"] - 1.0)
            and venk["w46"]["Integrated_MAGI_D"]["std_ratio"]["mean"] <= 1.35
        ),
        "spont_rawrandi_joint9d_cov90_improved": bool(
            rr["w46"]["Integrated_MAGI_D"]["joint_9d_cov90"]["mean"] > rr["w46"]["Legacy_D5B"]["joint_9d_cov90"]["mean"]
            and int_w["joint_9d_cov90"]["mean"] >= 0.70
        ),
        "spont_es_no_degradation": bool(int_w["es_norm"]["mean"] <= 1.03 * leg_w["es_norm"]["mean"]),
        "spont_freerun_180s_all_finite": bool(
            int_fr["full_finite"]
            and 0.5 <= int_fr["std_ratio"]["median"] <= 1.8
            and 0.5 <= int_fr["full_var_drift_ratio"]["median"] <= 2.0
        ),
        "evoked_real_shared_improves_direct_and_1hop": bool(
            sh["direct_mse"] < noo["direct_mse"] and sh["hop1_mse"] < noo["hop1_mse"]
        ),
        "evoked_real_180s_pulsed_freerun_all_finite": bool(
            er["pulsed_freerun_180s"]["all_finite"]
            and 0.4 <= er["pulsed_freerun_180s"]["vdr_median"] <= 2.5
        ),
        "evoked_hon_unified_beats_noopto_and_recovers_variance": bool(
            eh_u["hop1_mse"] < eh_n["hop1_mse"]
            and eh_u["target_over_off"] > 3.0
            and 0.3 <= eh_v["total_mc_var_ratio"] <= 2.0
            and eh_v["cov90"] >= 0.70
        ),
    }

    payload = {
        "schema": "magi_d.consolidation_d5_3_results.v1",
        "protocol": proto,
        "spont": sp,
        "evoked_real": er,
        "evoked_hon": eh,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Consolidation Batch 2 D5.3 benchmark.")
    parser.add_argument("--track", choices=("spont", "evoked_real", "evoked_hon", "merge"), required=True)
    args = parser.parse_args()
    if args.track == "spont":
        res = run_spont_track()
        print("Zero-u diff:", res["zero_u_max_abs_diff"])
        print("ALL_41 W_46 Legacy vs Integrated:")
        for ak, v in res["summary"]["ALL_41"]["w46"].items():
            print(
                f"  {ak:20s} R2={v['r2']['mean']:.4f} ES={v['es_norm']['mean']:.4f} VS05={v['vs_05']['mean']:.4f} "
                f"StdR={v['std_ratio']['mean']:.3f} Cov90={v['marginal_cov90']['mean']:.3f} J9D90={v['joint_9d_cov90']['mean']:.3f}"
            )
    elif args.track == "evoked_real":
        res = run_evoked_real_track()
        print("\n=== RawRandi_top26 Unified Evoked Summary ===")
        for ak, v in res["summary"].items():
            print(f"  {ak:26s} dir={v['direct_mse']:.4f} h1={v['hop1_mse']:.4f} h1r={v['hop1_kernel_corr']:.4f} ES={v['hop1_es']:.4f} d/o={v['target_over_off']:.3f}")
        print("180s Pulsed FreeRun:", res["pulsed_freerun_180s"])
    elif args.track == "evoked_hon":
        res = run_evoked_hon_track()
        print("H/on Unified vs NoOpto:", json.dumps(res, indent=1))
    else:
        res = merge_and_gate()
        passed = sum(1 for v in res["gates"].values() if v)
        print(f"D5.3 Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
