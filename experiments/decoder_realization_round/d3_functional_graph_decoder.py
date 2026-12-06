"""D3: Functional Graph Decoder benchmark (D3-sim on SVI H/off & H/on + D3-real on RawRandi top26)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    FunctionalGraphDecoder,
    OrthogonalStatefulDecoder,
    build_graph_controls,
    load_anatomical_connectome,
    map_recording_connectome,
    orthogonal_residual_std,
)

DEFAULT_SIM_PATH = ROUND_DIR / "d3_sim_results.json"
DEFAULT_REAL_PATH = ROUND_DIR / "d3_real_results.json"
DEFAULT_OUT_PATH = ROUND_DIR / "d3_results.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.d3_functional_graph.v1",
        "arms": [
            "D3-0_NoOpto",
            "D3-A_ZeroGraph",
            "D3-B_SharedGraph",
            "D3-C1_SignedConnectomeGraph",
            "D3-C2_StateDependentGraph",
            "D3-D_DataDrivenGraph",
        ],
        "controls": ["ZeroGraph", "Intact", "Disjoint", "DegreeMatched"],
        "tau_bins_s": [0.5, 1.5, 3.5, 7.5],
        "sim_T_repeated": 1200,
        "sim_T_unseen": 1000,
        "real_cohort": "RawRandi_top26_fold2",
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _eval_pulse_windows(
    pred: np.ndarray,
    truth: np.ndarray,
    base_pred: np.ndarray,
    pulses: Sequence[Tuple[int, int]],
    A_intact: np.ndarray,
    eval_len: int = 10,
    baseline_len: int = 4,
) -> dict[str, Any]:
    """Stratified evaluation on Direct (i=j), 1-hop Neighbors (i in N(j)), Off-target (i!=j)."""
    T, C = truth.shape
    dir_mses, hop1_mses, off_mses = [], [], []
    dir_abs, off_abs = [], []
    k_true_dir, k_hat_dir = [], []
    k_true_h1, k_hat_h1 = [], []
    k_true_off, k_hat_off = [], []
    n_hop1_pulses = 0

    for j, t0 in pulses:
        if t0 + 1 + eval_len > T or t0 < baseline_len:
            continue
        win = slice(t0 + 1, t0 + 1 + eval_len)
        b_win = slice(t0 - baseline_len, t0)
        y_w = truth[win]
        p_w = pred[win]

        # Evoked response kernels above pre-pulse baseline (no test leakage).
        y_k = y_w - np.mean(truth[b_win], axis=0, keepdims=True)
        p_k = p_w - np.mean(pred[b_win], axis=0, keepdims=True)

        dir_mses.append(float(np.mean((p_w[:, j] - y_w[:, j]) ** 2)))
        dir_abs.append(float(np.mean(np.abs(p_k[:, j]))))
        k_true_dir.append(y_k[:, j])
        k_hat_dir.append(p_k[:, j])

        off_mask = np.ones(C, dtype=bool)
        off_mask[j] = False
        off_mses.append(float(np.mean((p_w[:, off_mask] - y_w[:, off_mask]) ** 2)))
        off_abs.append(float(np.mean(np.abs(p_k[:, off_mask]))))
        k_true_off.append(y_k[:, off_mask].reshape(-1))
        k_hat_off.append(p_k[:, off_mask].reshape(-1))

        nbrs = np.flatnonzero(A_intact[:, j])
        nbrs = nbrs[nbrs != j]
        if nbrs.size > 0:
            n_hop1_pulses += 1
            hop1_mses.append(float(np.mean((p_w[:, nbrs] - y_w[:, nbrs]) ** 2)))
            k_true_h1.append(y_k[:, nbrs].reshape(-1))
            k_hat_h1.append(p_k[:, nbrs].reshape(-1))

    def _corr(a_list: list[np.ndarray], b_list: list[np.ndarray]) -> float | None:
        if not a_list:
            return None
        a = np.concatenate(a_list)
        b = np.concatenate(b_list)
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    # Baseline NoOpto MSE for R2 calculation is tracked externally; report raw MSE + corr + contrast here.
    t_over_off = (float(np.mean(dir_abs)) / max(float(np.mean(off_abs)), 1e-12)) if dir_abs else None
    return {
        "n_pulses": len(dir_mses),
        "n_hop1_pulses": int(n_hop1_pulses),
        "direct_mse": float(np.mean(dir_mses)) if dir_mses else None,
        "hop1_mse": float(np.mean(hop1_mses)) if hop1_mses else None,
        "offtarget_mse": float(np.mean(off_mses)) if off_mses else None,
        "direct_kernel_corr": _corr(k_true_dir, k_hat_dir),
        "hop1_kernel_corr": _corr(k_true_h1, k_hat_h1),
        "offtarget_kernel_corr": _corr(k_true_off, k_hat_off),
        "target_over_off": t_over_off,
    }


def _open_loop_pulse_base_predictions(
    dec_a: OrthogonalStatefulDecoder,
    chart: CausalPCAChart,
    y_std: np.ndarray,
    x: np.ndarray,
    s: np.ndarray,
    o: np.ndarray,
    dt: float,
    pulses: Sequence[Tuple[int, int]],
    test_start: int,
    test_end: int,
    eval_len: int = 10,
    baseline_len: int = 4,
) -> np.ndarray:
    """For test pulses starting at t0, freeze o_perp at t0-1 over [t0-baseline_len .. t0+eval_len] (zero future y!)."""
    z_full = orthogonal_residual_std(chart, y_std)
    r_prefix, _ = dec_a.stateful.predict_mean_sequence(x[:test_end], s[:test_end], o[:test_end], dt=dt)
    o_pred_prefix, _ = dec_a.anchor.predict_sequence(z_full[:test_end])
    base = r_prefix + o_pred_prefix
    for _, t0 in pulses:
        u = max(t0 - 1, test_start - 1)
        end = min(test_end, t0 + 1 + eval_len)
        if u >= 0 and t0 < end:
            o_u = dec_a.anchor.step(o_pred_prefix[u], z_full[u])
            base[t0:end] = r_prefix[t0:end] + o_u[None, :]
    return base


def _run_sim_protocol(
    model,
    theta_draws: Sequence[Mapping[str, Any]],
    use_ssm_eps: bool,
    stim: np.ndarray,
    pulses_all: Sequence[Tuple[int, int]],
    fit_end: int,
    cal_end: int,
    connectome,
    arms_spec: Sequence[Tuple[str, str, Sequence[str]]],
    seed: int,
    dt: float = 0.5,
) -> dict[str, Any]:
    import d0_evoked_world as d0e

    y_ens, _, _ = d0e._rollout(model, stim, theta_draws, use_ssm_eps=use_ssm_eps, seed=seed)
    T, C = stim.shape
    ctrls = build_graph_controls(connectome.A_union, valid_node_mask=np.ones(C, dtype=bool), seed=seed)
    test_pulses = [(j, t0 - cal_end) for j, t0 in pulses_all if t0 >= cal_end]

    per_draw_arms: dict[str, list[dict[str, Any]]] = {}
    for draw_i in range(y_ens.shape[0]):
        y = y_ens[draw_i]
        chart = CausalPCAChart(dim=3).fit(y[:fit_end])
        y_std = chart.standardize(y)
        x = chart.project_std(y_std)
        huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=10)
        s, o = huber.transform(x)

        dec_a = OrthogonalStatefulDecoder().fit(
            chart,
            y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
            y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
            dt=dt,
        )
        base_fit, _ = dec_a.predict_mean_sequence(chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end], dt=dt)
        base_cal, (r_cal_end, o_cal_end) = dec_a.predict_mean_sequence(
            chart, y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
            dt=dt, s_prev_init=s[fit_end - 1],
        )
        # Open-loop per-pulse base in test (zero future y inside pulse window).
        base_full = _open_loop_pulse_base_predictions(
            dec_a, chart, y_std, x, s, o, dt,
            [(j, t0) for j, t0 in pulses_all if t0 >= cal_end],
            test_start=cal_end, test_end=T, eval_len=10,
        )
        base_test = base_full[cal_end:T]
        res_fit = y_std[:fit_end] - base_fit
        res_cal = y_std[fit_end:cal_end] - base_cal
        decay_ch = dec_a.stateful.decay_per_channel_

        # Precompute psi at fit_end and cal_end for clean causal continuation.
        from decoder.functional_graph import causal_lag_basis

        psi_fit = causal_lag_basis(stim[:fit_end], dt=dt)
        psi_cal = causal_lag_basis(stim[fit_end:cal_end], dt=dt, psi0=psi_fit[-1])

        for arm_name, mode, ctrl_names in arms_spec:
            for ctrl in ctrl_names:
                key = f"{arm_name}__{ctrl}" if len(ctrl_names) > 1 or arm_name in ("D3-B_SharedGraph", "D3-C1_SignedConnectomeGraph", "D3-C2_StateDependentGraph") else arm_name
                mask = ctrls[ctrl]
                fg = FunctionalGraphDecoder(mode=mode).fit(
                    stim[:fit_end], res_fit,
                    stim[fit_end:cal_end], res_cal,
                    dt=dt,
                    decay_per_channel=decay_ch,
                    A_mask=mask,
                    A_gap=(connectome.A_gap if ctrl == "Intact" else mask),
                    A_chem=(connectome.A_chem if ctrl == "Intact" else mask),
                    s_fit=s[:fit_end], o_fit=o[:fit_end],
                    s_cal=s[fit_end:cal_end], o_cal=o[fit_end:cal_end],
                    valid_node_mask=np.ones(C, dtype=bool),
                    target_edge_budget=int(np.count_nonzero(connectome.A_union)),
                )
                delta_test = fg.predict_delta(
                    stim[cal_end:T], dt=dt, decay_per_channel=decay_ch,
                    s_seq=s[cal_end:T], o_seq=o[cal_end:T], psi0=psi_cal[-1],
                )
                pred_test = base_test + delta_test
                sc = _eval_pulse_windows(
                    pred_test, y_std[cal_end:T], base_test, test_pulses, connectome.A_union, eval_len=10
                )
                per_draw_arms.setdefault(key, []).append(sc)

    agg: dict[str, Any] = {}
    for key, rows in per_draw_arms.items():
        agg[key] = {
            mk: float(np.mean([r[mk] for r in rows])) if all(r[mk] is not None for r in rows) else None
            for mk in rows[0]
        }
    return agg


def run_sim_track(output_path: Path = DEFAULT_SIM_PATH, seed: int = 20261206) -> dict[str, Any]:
    import d0_evoked_world as d0e
    import os
    import torch

    connectome = load_anatomical_connectome()
    out_deg = np.sum(connectome.A_union, axis=0)
    top_targets = np.argsort(out_deg)[::-1]

    prev_cwd = os.getcwd()
    os.chdir(d0e.GLOWING_REPO)
    try:
        hoff = d0e._load_model(d0e.HOFF_TGZ_PATH, d0e.HOFF_MEMBER)
        hon = d0e._load_model(d0e.HON_TGZ_PATH, d0e.HON_MEMBER)
        med_off = d0e._conditional_median(hoff)
        med_on = d0e._conditional_median(hon)
        C = int(hoff.neuron_dim)

        # Protocol A: Repeated-target (T=1200, 24 targets repeated across fit/cal/test).
        T_rep = 1200
        fit_end_r, cal_end_r = 600, 900
        rep_targets = [int(t) for t in top_targets[:24]]
        stim_rep = np.zeros((T_rep, C), dtype=np.float32)
        pulses_rep: list[Tuple[int, int]] = []
        # 24 fit pulses (k=0..23 -> t0=20..572), 12 cal pulses (600..864), 12 test pulses (900..1164)
        for k in range(24):
            t0 = 20 + k * 24
            tgt = rep_targets[k]
            stim_rep[t0 : t0 + 4, tgt] = 2.0
            pulses_rep.append((tgt, t0))
        for k in range(12):
            t0 = 600 + k * 24
            tgt = rep_targets[(2 * k) % 24]
            stim_rep[t0 : t0 + 4, tgt] = 2.0
            pulses_rep.append((tgt, t0))
        for k in range(12):
            t0 = 900 + k * 24
            tgt = rep_targets[(2 * k + 1) % 24]
            stim_rep[t0 : t0 + 4, tgt] = 2.0
            pulses_rep.append((tgt, t0))

        rep_arms = [
            ("D3-0_NoOpto", "no_opto", ("ZeroGraph",)),
            ("D3-A_ZeroGraph", "zero_graph", ("ZeroGraph",)),
            ("D3-B_SharedGraph", "shared_graph", ("Intact", "Disjoint", "DegreeMatched")),
            ("D3-C1_SignedConnectomeGraph", "signed_graph", ("Intact", "Disjoint", "DegreeMatched")),
            ("D3-C2_StateDependentGraph", "state_dependent_graph", ("Intact", "Disjoint", "DegreeMatched")),
            ("D3-D_DataDrivenGraph", "data_driven_graph", ("Intact",)),
        ]
        print("[D3-sim] Running Repeated-Target on H/off...", flush=True)
        rep_hoff = _run_sim_protocol(
            hoff, [med_off], False, stim_rep, pulses_rep, fit_end_r, cal_end_r, connectome, rep_arms, seed=seed
        )
        print("[D3-sim] Running Repeated-Target on H/on (4 draws)...", flush=True)
        rep_hon = _run_sim_protocol(
            hon, [med_on] * 4, True, stim_rep, pulses_rep, fit_end_r, cal_end_r, connectome, rep_arms, seed=seed + 10
        )

        # Protocol B: Unseen-target (T=1000, disjoint fit/cal/test target sets).
        T_uns = 1000
        fit_end_u, cal_end_u = 500, 750
        uns_fit = [int(t) for t in top_targets[:20]]
        uns_cal = [int(t) for t in top_targets[20:30]]
        uns_test = [int(t) for t in top_targets[30:40]]
        stim_uns = np.zeros((T_uns, C), dtype=np.float32)
        pulses_uns: list[Tuple[int, int]] = []
        for k, tgt in enumerate(uns_fit):
            t0 = 20 + k * 24
            stim_uns[t0 : t0 + 4, tgt] = 2.0
            pulses_uns.append((tgt, t0))
        for k, tgt in enumerate(uns_cal):
            t0 = 510 + k * 22
            stim_uns[t0 : t0 + 4, tgt] = 2.0
            pulses_uns.append((tgt, t0))
        for k, tgt in enumerate(uns_test):
            t0 = 760 + k * 22
            stim_uns[t0 : t0 + 4, tgt] = 2.0
            pulses_uns.append((tgt, t0))

        uns_arms = [
            ("D3-0_NoOpto", "no_opto", ("ZeroGraph",)),
            ("D3-A_ZeroGraph", "zero_graph", ("ZeroGraph",)),
            ("D3-B_SharedGraph", "shared_graph", ("Intact", "Disjoint", "DegreeMatched")),
        ]
        print("[D3-sim] Running Unseen-Target zero-shot on H/off...", flush=True)
        uns_hoff = _run_sim_protocol(
            hoff, [med_off], False, stim_uns, pulses_uns, fit_end_u, cal_end_u, connectome, uns_arms, seed=seed + 20
        )
    finally:
        os.chdir(prev_cwd)

    payload = {
        "schema": "magi_d.d3_sim_results.v1",
        "repeated_target_hoff": rep_hoff,
        "repeated_target_hon": rep_hon,
        "unseen_target_hoff": uns_hoff,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _extract_randi_stimulus_matrix(
    rec: Mapping[str, Any],
    entry: Mapping[str, Any],
) -> Tuple[np.ndarray, list[Tuple[int, int]]]:
    import h6_c15_long_cohort_batch1_card as h6_c15

    T = rec["y"].shape[0]
    C = rec["channels"]
    kept_idx = np.flatnonzero(np.asarray(rec["kept_channel_mask"], dtype=bool))
    raw_to_kept = {int(r): int(k) for k, r in enumerate(kept_idx.tolist())}
    pulse = np.repeat(
        np.asarray(h6_c15.RANDI_PULSE_LEVELS, dtype=np.float64),
        np.asarray(h6_c15.RANDI_PULSE_WIDTHS, dtype=np.int64),
    )
    targs = (
        np.atleast_1d(np.loadtxt(entry["stim_neurons_path"], dtype=np.int64))
        if Path(entry["stim_neurons_path"]).is_file()
        else np.empty(0, dtype=np.int64)
    )
    starts = (
        np.atleast_1d(np.loadtxt(entry["stim_starts_path"], dtype=np.int64))
        if Path(entry["stim_starts_path"]).is_file()
        else np.empty(0, dtype=np.int64)
    )
    u_seq = np.zeros((T, C), dtype=np.float64)
    events: list[Tuple[int, int]] = []
    for tgt, st in zip(targs.tolist(), starts.tolist()):
        if int(tgt) in raw_to_kept and 0 <= int(st) < T:
            k_tgt = raw_to_kept[int(tgt)]
            end = min(T, int(st) + int(pulse.size))
            u_seq[int(st) : end, k_tgt] = np.maximum(u_seq[int(st) : end, k_tgt], pulse[: end - int(st)])
            events.append((k_tgt, int(st)))
    events.sort(key=lambda x: x[1])
    return u_seq, events


def run_real_track(output_path: Path = DEFAULT_REAL_PATH, seed: int = 20261206) -> dict[str, Any]:
    import h6_c15_long_cohort_batch1_card as h6_c15
    import d2_orthogonal_coupled_residual as d2
    from decoder.functional_graph import causal_lag_basis

    connectome = load_anatomical_connectome()
    cands = h6_c15.list_raw_randi_candidates(stratum="top26")
    records_out: list[dict[str, Any]] = []

    arms_spec = [
        ("D3-0_NoOpto", "no_opto", ("ZeroGraph",)),
        ("D3-A_ZeroGraph", "zero_graph", ("ZeroGraph",)),
        ("D3-B_SharedGraph", "shared_graph", ("Intact", "Disjoint", "DegreeMatched")),
        ("D3-C1_SignedConnectomeGraph", "signed_graph", ("Intact", "Disjoint", "DegreeMatched")),
        ("D3-C2_StateDependentGraph", "state_dependent_graph", ("Intact",)),
        ("D3-D_DataDrivenGraph", "data_driven_graph", ("Intact",)),
    ]

    for idx, entry in enumerate(cands):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="valid_pulse")
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        p = d2._prepare_record(rec, fold_spec)
        fs, fe, cs, ce, ts, te = (
            p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
        )
        dt = float(p["dt"])
        u_seq, events = _extract_randi_stimulus_matrix(rec, entry)
        lp = Path(entry["gcamp_path"]).with_name(f"{entry['sample_id']}_labels.txt")
        raw_labels = lp.read_text(encoding="utf-8").splitlines() if lp.is_file() else []
        A_gap_r, A_chem_r, A_intact_r, uniq_mask = map_recording_connectome(
            raw_labels, rec["kept_channel_mask"], connectome
        )

        # Kept test events (require pre-pulse baseline & 10-frame / 5s response window).
        eval_len = min(10, int(rec.get("H_step", 10)))
        test_events = [(j, st) for j, st in events if ts + 4 <= st and st + 1 + eval_len <= te]
        # Prefer isolated test events when available, else use all test events.
        iso_events = [
            (j, st)
            for idx_e, (j, st) in enumerate(test_events)
            if all(idx_e == idx_o or abs(st - st_o) >= 12 for idx_o, (_, st_o) in enumerate(test_events))
        ]
        used_events = iso_events if len(iso_events) >= 2 else test_events
        if not used_events:
            continue

        dec_a = OrthogonalStatefulDecoder().fit(
            p["chart"],
            p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
            p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
            dt=dt,
        )
        base_fit, _ = dec_a.predict_mean_sequence(
            p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], dt=dt
        )
        base_cal, _ = dec_a.predict_mean_sequence(
            p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
            dt=dt, s_prev_init=p["s"][cs - 1],
        )
        base_full = _open_loop_pulse_base_predictions(
            dec_a, p["chart"], p["y_std"], p["x"], p["s"], p["o"], dt,
            used_events, test_start=ts, test_end=te, eval_len=eval_len,
        )
        res_fit = p["y_std"][fs:fe] - base_fit
        res_cal = p["y_std"][cs:ce] - base_cal
        decay_ch = dec_a.stateful.decay_per_channel_
        ctrls = build_graph_controls(A_intact_r, valid_node_mask=uniq_mask, seed=seed + idx)
        psi_fit = causal_lag_basis(u_seq[fs:fe], dt=dt)
        psi_cal = causal_lag_basis(u_seq[cs:ce], dt=dt, psi0=psi_fit[-1])

        test_pulses_local = [(j, st - ts) for j, st in used_events]
        arms_res: dict[str, Any] = {}
        for arm_name, mode, ctrl_names in arms_spec:
            for ctrl in ctrl_names:
                key = f"{arm_name}__{ctrl}" if len(ctrl_names) > 1 or arm_name in ("D3-B_SharedGraph", "D3-C1_SignedConnectomeGraph") else arm_name
                mask = ctrls[ctrl]
                fg = FunctionalGraphDecoder(mode=mode).fit(
                    u_seq[fs:fe], res_fit,
                    u_seq[cs:ce], res_cal,
                    dt=dt,
                    decay_per_channel=decay_ch,
                    A_mask=mask,
                    A_gap=(A_gap_r if ctrl == "Intact" else mask),
                    A_chem=(A_chem_r if ctrl == "Intact" else mask),
                    s_fit=p["s"][fs:fe], o_fit=p["o"][fs:fe],
                    s_cal=p["s"][cs:ce], o_cal=p["o"][cs:ce],
                    valid_node_mask=uniq_mask,
                    target_edge_budget=max(int(np.count_nonzero(A_intact_r)), p["y_std"].shape[1]),
                )
                delta_test = fg.predict_delta(
                    u_seq[ts:te], dt=dt, decay_per_channel=decay_ch,
                    s_seq=p["s"][ts:te], o_seq=p["o"][ts:te], psi0=psi_cal[-1],
                )
                pred_test = base_full[ts:te] + delta_test
                arms_res[key] = _eval_pulse_windows(
                    pred_test, p["y_std"][ts:te], base_full[ts:te], test_pulses_local, A_intact_r, eval_len=eval_len
                )

        n_hop1 = arms_res["D3-0_NoOpto"]["n_hop1_pulses"]
        print(
            f"[D3-real] rec={rec['record_id']:4s} C={rec['channels']:3d} uniq={int(np.sum(uniq_mask)):2d} "
            f"edges={int(np.count_nonzero(A_intact_r)):3d} pulses={len(used_events):2d} hop1_pulses={n_hop1:2d}",
            flush=True,
        )
        records_out.append(
            {
                "record_id": str(rec["record_id"]),
                "channels": int(rec["channels"]),
                "n_unique_mapped": int(np.sum(uniq_mask)),
                "n_anatomical_edges": int(np.count_nonzero(A_intact_r)),
                "n_test_pulses": len(used_events),
                "n_hop1_pulses": int(n_hop1),
                "arms": arms_res,
            }
        )

    # Aggregate direct metrics over all eligible records and 1-hop metrics ONLY over records with >=1 hop1 pulse.
    all_keys = list(records_out[0]["arms"].keys())
    direct_agg: dict[str, Any] = {}
    hop1_records = [r for r in records_out if r["n_hop1_pulses"] > 0]
    for k in all_keys:
        d_mses = [r["arms"][k]["direct_mse"] for r in records_out if r["arms"][k]["direct_mse"] is not None]
        o_mses = [r["arms"][k]["offtarget_mse"] for r in records_out if r["arms"][k]["offtarget_mse"] is not None]
        d_corr = [r["arms"][k]["direct_kernel_corr"] for r in records_out if r["arms"][k]["direct_kernel_corr"] is not None]
        t_over = [r["arms"][k]["target_over_off"] for r in records_out if r["arms"][k]["target_over_off"] is not None]
        h_mses = [r["arms"][k]["hop1_mse"] for r in hop1_records if r["arms"][k]["hop1_mse"] is not None]
        h_corr = [r["arms"][k]["hop1_kernel_corr"] for r in hop1_records if r["arms"][k]["hop1_kernel_corr"] is not None]
        direct_agg[k] = {
            "n_direct_records": len(d_mses),
            "direct_mse": float(np.mean(d_mses)) if d_mses else None,
            "offtarget_mse": float(np.mean(o_mses)) if o_mses else None,
            "direct_kernel_corr": float(np.mean(d_corr)) if d_corr else None,
            "target_over_off": float(np.mean(t_over)) if t_over else None,
            "n_hop1_records": len(h_mses),
            "hop1_mse": float(np.mean(h_mses)) if h_mses else None,
            "hop1_kernel_corr": float(np.mean(h_corr)) if h_corr else None,
        }

    dir_wins = sum(
        1
        for r in records_out
        if (r["arms"]["D3-A_ZeroGraph"]["direct_mse"] or 1e9) < (r["arms"]["D3-0_NoOpto"]["direct_mse"] or 0.0)
    )
    payload = {
        "schema": "magi_d.d3_real_results.v1",
        "schedule_caveat": "RawRandi stim_neurons.txt/stim_volume_i.txt are post-hoc logs, not verified forecast-time plans.",
        "n_eligible_records": len(records_out),
        "n_hop1_eligible_records": len(hop1_records),
        "direct_wins_D3A_vs_D30": int(dir_wins),
        "summary": direct_agg,
        "records": records_out,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def merge_and_gate(
    sim_path: Path = DEFAULT_SIM_PATH,
    real_path: Path = DEFAULT_REAL_PATH,
    output_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    proto = frozen_protocol_descriptor()
    sim = json.loads(sim_path.read_text(encoding="utf-8"))
    real = json.loads(real_path.read_text(encoding="utf-8"))

    rep_off = sim["repeated_target_hoff"]
    rep_on = sim["repeated_target_hon"]
    c1_int = rep_off["D3-C1_SignedConnectomeGraph__Intact"]
    c1_zero = rep_off["D3-A_ZeroGraph"]
    c1_dis = rep_off["D3-C1_SignedConnectomeGraph__Disjoint"]
    c1_deg = rep_off["D3-C1_SignedConnectomeGraph__DegreeMatched"]
    c2_int = rep_off["D3-C2_StateDependentGraph__Intact"]

    hop1_zero = c1_zero["hop1_mse"]
    hop1_int = c1_int["hop1_mse"]

    real_sum = real["summary"]
    n_el = max(real["n_eligible_records"], 1)
    gates = {
        "sim_direct_target_over_off_gt_3": bool((c1_int["target_over_off"] or 0.0) > 3.0),
        "sim_direct_test_kernel_corr_gt_0.5": bool((c1_int["direct_kernel_corr"] or 0.0) > 0.50),
        "sim_hop1_intact_reduces_mse_ge_15pct_vs_zero": bool(hop1_int is not None and hop1_zero is not None and hop1_int <= 0.85 * hop1_zero),
        "sim_hop1_intact_beats_disjoint_and_degreematched": bool(
            hop1_int is not None and c1_dis["hop1_mse"] is not None and c1_deg["hop1_mse"] is not None
            and hop1_int < c1_dis["hop1_mse"] and hop1_int < c1_deg["hop1_mse"]
        ),
        "sim_state_dep_beats_c1_both_hoff_and_hon": bool(
            c2_int["hop1_mse"] < c1_int["hop1_mse"]
            and rep_on["D3-C2_StateDependentGraph__Intact"]["hop1_mse"] < rep_on["D3-C1_SignedConnectomeGraph__Intact"]["hop1_mse"]
        ),
        "real_direct_D3A_wins_ge_70pct": bool(real["direct_wins_D3A_vs_D30"] >= 0.70 * n_el),
        "real_hop1_has_ge_5_records": bool(real["n_hop1_eligible_records"] >= 5),
        "real_hop1_intact_beats_disjoint_and_degreematched": bool(
            real["n_hop1_eligible_records"] >= 5
            and real_sum["D3-C1_SignedConnectomeGraph__Intact"]["hop1_mse"] is not None
            and real_sum["D3-C1_SignedConnectomeGraph__Intact"]["hop1_mse"] < real_sum["D3-C1_SignedConnectomeGraph__Disjoint"]["hop1_mse"]
            and real_sum["D3-C1_SignedConnectomeGraph__Intact"]["hop1_mse"] < real_sum["D3-C1_SignedConnectomeGraph__DegreeMatched"]["hop1_mse"]
        ),
    }
    payload = {
        "schema": "magi_d.d3_results.v1",
        "protocol": proto,
        "sim": sim,
        "real": real,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D3 functional graph decoder benchmark.")
    parser.add_argument("--track", choices=("sim", "real", "merge"), required=True)
    args = parser.parse_args()
    if args.track == "sim":
        res = run_sim_track()
        for sec in ("repeated_target_hoff", "repeated_target_hon", "unseen_target_hoff"):
            print(f"\n=== {sec} ===")
            for k, v in res[sec].items():
                print(f"  {k:44s} dirMSE={v['direct_mse']} hop1MSE={v['hop1_mse']} hop1Corr={v['hop1_kernel_corr']} dir/off={v['target_over_off']}")
    elif args.track == "real":
        res = run_real_track()
        print(f"\n=== D3-real (eligible={res['n_eligible_records']}, hop1={res['n_hop1_eligible_records']}, D3A_wins={res['direct_wins_D3A_vs_D30']}) ===")
        for k, v in res["summary"].items():
            print(f"  {k:44s} dirMSE={v['direct_mse']} hop1MSE={v['hop1_mse']} hop1Corr={v['hop1_kernel_corr']} dir/off={v['target_over_off']}")
    else:
        res = merge_and_gate()
        print("D3 Gates:", json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
