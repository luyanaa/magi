"""H6-C16: Analytical External Validation — Batch 2 (Behavioral State Stratification, High-Dim Stress & Subspace Capacity).

Addresses the three follow-ups identified in Batch 1 (C15):
  Stage A — HF_Nichols2017 (c_elegans_hf, n=44, 3.003 Hz, 16 blocks = 1080 s):
    * Native 2x2 biological design: strain (N2 vs npr1) x state (lethargus quiescence 'let' vs
      awake pre-lethargus 'prelet') at matched PCA3_EV (~0.65). Tests whether state-dependent
      adaptation & PlainEWMA replicate across quiescent vs aroused regimes.

  Stage B — HF_Venkatachalam2024 (c_elegans_hf, n=22, 3.003 Hz, 29 blocks = 1830 s, 185-189 ch):
    * High-channel, long-horizon stress test (intermediate PCA3_EV ~0.56, 17-block Fold 2 test)
      bridging Kaplan2020 (30-50 ch) and RawRandi (90-250 ch).

  Stage C — RawRandi_clean14 Subspace Capacity Diagnostic (exported_data, n=14, opto='valid_pulse'):
    * Tests cleanly on identical top-3 PCA evaluation coordinates x[:, :3]:
      (1) Orthogonal SelfZ capacity expansion d_h=3 vs d_h=8 (full C15 pipeline);
      (2) Linear VAR2_raw_kD macro state dimension sweep k in {3, 6, 12, 24} rolled out in k-D
          with inner.val W_46 top-3 selection, tracing the exact bias-variance U-curve between
          Ref_VAR2_raw_3D (k=3) and Arm4_fullY_lagY_Ridge (all channels).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_late_path_replication_card as h6_late

DEFAULT_OUT_DIR = ROUND_DIR
VAR2_KD_LIST = (3, 6, 12, 24)
VAR2_KD_ETA_GRID = (0.05, 0.10, 0.25, 0.50, 0.80, 0.95)


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return deterministic JSON descriptor + SHA256 lock for C16 Batch 2."""
    spec = {
        "schema": "omp.long_cohort_batch2.h6_c16_protocol.v1",
        "c15_protocol_sha256": h6_c15.frozen_protocol_descriptor()["protocol_sha256"],
        "nichols_origin": "Nichols2017",
        "venkatachalam_origin": "Venkatachalam2024",
        "randi_diag_stratum": "clean14_valid_pulse",
        "randi_selfz_dh_grid": [3, 8],
        "randi_var2_kd_grid": list(VAR2_KD_LIST),
        "randi_var2_kd_eta_grid": list(VAR2_KD_ETA_GRID),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


# --------------------------------------------------------------------------------------
# 1. Nichols2017 2x2 & Cross-Cohort Runners (Stages A & B)
# --------------------------------------------------------------------------------------
def summarize_by_subgroup(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate W_46_mean, W_46_fold_2, and W_68_mean by cohort_meta['subgroup']."""
    per_unit = summary["per_unit"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for u in per_unit.values():
        grouped[str(u["cohort_meta"].get("subgroup", "all"))].append(u)

    out: dict[str, Any] = {}
    key_contrasts = (
        "C15_FixedGate_NoAdapt_Arm2__minus__C15_Arm1_3D_Frozen",
        "C15_PlainEWMA_NoAdapt__minus__C15_FixedGate_NoAdapt_Arm2",
        "C15_PlainEWMA_Bias__minus__C15_PlainEWMA_NoAdapt",
        "C15_PlainEWMA_TTT__minus__C15_PlainEWMA_NoAdapt",
        "C15_PlainEWMA_TTT__minus__C15_Arm1_3D_Frozen",
        "C15_PlainEWMA_TTT__minus__C5_VAR2_h29_orig",
        "C15_PlainEWMA_TTT__minus__Ref_VAR2_raw_3D",
        "C15_PlainEWMA_TTT__minus__Arm4_fullY_lagY_Ridge",
    )
    for grp, ulist in sorted(grouped.items()):
        g_row: dict[str, Any] = {
            "n_units": len(ulist),
            "median_pca3_ev": float(np.median([u["regime_diagnostics_f2"]["pca3_ev_fit"] for u in ulist])),
            "median_slow_var_share_f2": float(np.median([u["regime_diagnostics_f2"]["slow_var_share_test"] for u in ulist])),
            "median_init_shift_f2": float(np.median([u["regime_diagnostics_f2"]["init_slow_shift_norm"] for u in ulist])),
            "median_burst_p99_f2": float(np.median([u["regime_diagnostics_f2"]["arm1_w46_cen_p99_over_med"] for u in ulist])),
        }
        for sp in ("W_46_mean", "W_46_fold_2", "W_68_mean", "W_68_fold_2"):
            rows = [u[sp] for u in ulist if u[sp] is not None]
            if not rows:
                continue
            sp_out: dict[str, Any] = {
                "arm1_med_SE": float(np.median([r["C15_Arm1_3D_Frozen_SE"] for r in rows])),
                "arm1_mean_SE": float(np.mean([r["C15_Arm1_3D_Frozen_SE"] for r in rows])),
                "plain_ttt_med_SE": float(np.median([r["C15_PlainEWMA_TTT_SE"] for r in rows])),
                "plain_ttt_mean_SE": float(np.mean([r["C15_PlainEWMA_TTT_SE"] for r in rows])),
                "contrasts": {},
            }
            for ck in key_contrasts:
                if ck not in rows[0]:
                    continue
                lhs, rhs = ck.split("__minus__")
                deltas = np.array([float(r[ck]) for r in rows], dtype=np.float64)
                bases = np.array([float(r[f"{rhs}_SE"]) for r in rows], dtype=np.float64)
                rel_pct = 100.0 * deltas / np.maximum(bases, 1e-12)
                sp_out["contrasts"][ck] = {
                    "wins": int(np.count_nonzero(deltas < 0.0)),
                    "total": int(deltas.size),
                    "mean_delta_SE": float(np.mean(deltas)),
                    "median_delta_SE": float(np.median(deltas)),
                    "mean_rel_pct": float(np.mean(rel_pct)),
                    "median_rel_pct": float(np.median(rel_pct)),
                    "worst_delta_SE": float(np.max(deltas)),
                }
            g_row[sp] = sp_out
        out[grp] = g_row
    return out


def run_hf_origin_batch2(
    *,
    origin: str,
    limit: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all recordings of an HF origin cohort cleanly via C15 d_h=3 protocol."""
    lock = frozen_protocol_descriptor()
    entries = h6_c15.list_hf_origin_candidates(origin)
    if limit is not None:
        entries = entries[: int(limit)]
    tasks: dict[str, Any] = {}
    t_start = time.time()
    for i, entry in enumerate(entries, 1):
        t0 = time.time()
        rec = h6_c15.load_hf_record_from_entry(entry)
        print(
            f"[C16-{origin} {i}/{len(entries)}] id={rec['record_id']} C={rec['channels']} "
            f"blocks={rec['n_cycles']} group={rec['cohort_meta']['subgroup']}...",
            flush=True,
        )
        tasks.update(h6_c15.evaluate_record_folds(rec, d_h=3))
        print(f"   done id={rec['record_id']} in {time.time() - t0:.1f}s", flush=True)
        del rec
        gc.collect()

    summary = h6_c15.summarize_cohort_tasks(tasks)
    subgroups = summarize_by_subgroup(summary)
    default_name = f"c16_batch2_hf_{origin.lower()}.json"
    out_p = Path(output_path) if output_path is not None else (DEFAULT_OUT_DIR / default_name)
    payload = {
        "schema": "omp.long_cohort_batch2.h6_c16_hf_results.v1",
        "status": "ok",
        "cohort": f"HF_{origin}",
        "protocol_lock": lock,
        "elapsed_s": float(time.time() - t_start),
        "summary": summary,
        "subgroup_summary": subgroups,
        "tasks": tasks,
    }
    out_p.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    h6_c15._print_cohort_digest(f"C16 HF_{origin}", summary)
    if len(subgroups) > 1 and len(subgroups) <= 8:
        print(f"\n--- Subgroup Fold-2 / Mean Digest ({origin}) ---", flush=True)
        for grp, gr in subgroups.items():
            for sp in ("W_46_mean", "W_46_fold_2"):
                if sp not in gr:
                    continue
                c_p0 = gr[sp]["contrasts"]["C15_PlainEWMA_NoAdapt__minus__C15_FixedGate_NoAdapt_Arm2"]
                c_ttt = gr[sp]["contrasts"]["C15_PlainEWMA_TTT__minus__C15_PlainEWMA_NoAdapt"]
                c_a1 = gr[sp]["contrasts"]["C15_PlainEWMA_TTT__minus__C15_Arm1_3D_Frozen"]
                c_vr = gr[sp]["contrasts"]["C15_PlainEWMA_TTT__minus__Ref_VAR2_raw_3D"]
                print(
                    f"  {grp:12s} [{sp:11s}] (n={gr['n_units']:2d}, PCA3={gr['median_pca3_ev']:.3f}, Slow={gr['median_slow_var_share_f2']:.2f}): "
                    f"Ord0-Fix2={c_p0['mean_delta_SE']:+.4f} ({c_p0['wins']}/{c_p0['total']}) | "
                    f"TTT-Ord0={c_ttt['mean_delta_SE']:+.4f} ({c_ttt['wins']}/{c_ttt['total']}) | "
                    f"TTT-Arm1={c_a1['mean_delta_SE']:+.4f} ({c_a1['mean_rel_pct']:+.2f}%, {c_a1['wins']}/{c_a1['total']}) | "
                    f"vsVAR2r={c_vr['mean_delta_SE']:+.4f} ({c_vr['wins']}/{c_vr['total']})",
                    flush=True,
                )
    return payload


# --------------------------------------------------------------------------------------
# 2. Subspace Capacity Diagnostic on RawRandi clean14 (Stage C)
# --------------------------------------------------------------------------------------
def fit_top_k_pca_chart(frames: np.ndarray, k_dim: int) -> dict[str, Any]:
    """Fit top-k whitened PCA chart whose first 3 columns exactly match b1_core.PCAChart."""
    data = np.asarray(frames, dtype=np.float64)
    mean = np.mean(data, axis=0)
    raw_sd = np.std(data, axis=0, ddof=0)
    scale = np.where(raw_sd < 1e-6, 1.0, raw_sd)
    standardized = (data - mean) / scale
    cov = (standardized.T @ standardized) / float(data.shape[0])
    evals_all, evecs_all = np.linalg.eigh(0.5 * (cov + cov.T))
    k = min(int(k_dim), int(data.shape[1]))
    order = np.argsort(-evals_all, kind="stable")[:k]
    evals = evals_all[order].copy()
    comps = evecs_all[:, order].copy()
    if np.any(evals <= 1e-12):
        k_valid = int(np.count_nonzero(evals > 1e-12))
        evals = evals[:k_valid]
        comps = comps[:, :k_valid]
    for col in range(comps.shape[1]):
        pivot = int(np.argmax(np.abs(comps[:, col])))
        if comps[pivot, col] < 0.0:
            comps[:, col] *= -1.0
    return {
        "k": int(evals.size),
        "mean": mean,
        "scale": scale,
        "components": comps,
        "eigenvalues": evals,
        "pca_ev": float(np.sum(evals) / max(float(np.sum(np.maximum(evals_all, 0.0))), 1e-12)),
    }


def transform_top_k_pca(chart_k: Mapping[str, Any], values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    proj = ((data - chart_k["mean"]) / chart_k["scale"]) @ chart_k["components"]
    return proj / np.sqrt(chart_k["eigenvalues"])


def _rollout_linear_var2_top3(
    *,
    A_d: np.ndarray,
    B_d: np.ndarray,
    G_d: np.ndarray,
    b_d: np.ndarray,
    state_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    H_step: int,
    steps: int,
) -> np.ndarray:
    """Roll out k-D linear VAR2 over `steps` macro steps and slice exact top-3 coordinates."""
    Hs = int(H_step)
    n_orig = int(origins.size)
    cur = state_all[origins].copy()
    prv = state_all[origins - Hs].copy()
    pred_top3 = np.empty((n_orig, int(steps) * 3), dtype=np.float64)
    for j in range(int(steps)):
        drv_j = h6_c11b.driver_features_step(u_nom, origins + j * Hs, Hs, first_frame, half_period)
        nxt = b_d[None, :] + cur @ A_d.T + prv @ B_d.T + drv_j @ G_d.T
        pred_top3[:, 3 * j : 3 * (j + 1)] = nxt[:, :3]
        prv, cur = cur, nxt
    return pred_top3


def evaluate_var2_kd_on_top3(
    *,
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    k_dim: int,
) -> dict[str, Any]:
    """Fit linear VAR2 in top-k PCA coordinates (eta tuned on inner.val W_46 top-3 MSE) and score on exact x[:, :3]."""
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    Hs = int(rec["H_step"])
    cycle_frames = int(rec["cycle_frames"])
    min_origin = cycle_frames + Hs
    s0, s1 = h6_c11b.WINDOWS["W_46"]

    in_fit = list(fold_spec["inner"]["fit_cycles"])
    in_val = list(fold_spec["inner"]["validation_cycles"])
    fin_fit = list(fold_spec["final"]["fit_cycles"])
    fin_tst = list(fold_spec["final"]["test_cycles"])

    # Inner fit & val selection of eta minimizing W_46 MSE on exact top-3 PCA coordinates
    in_sl = slice(int(edges[int(in_fit[0])]), int(edges[int(in_fit[1])]))
    chart_in_k = fit_top_k_pca_chart(y[in_sl], k_dim=int(k_dim))
    k_eff_in = int(chart_in_k["k"])
    z_in = transform_top_k_pca(chart_in_k, y)

    io1, _, iw1 = h6_c2.enumerate_guarded_origins(edges, in_fit, future_offset=2 * Hs, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val, future_offset=6 * Hs, min_origin=min_origin)
    drv_if = h6_c11b.driver_features_step(u_nom, io1, Hs, first_frame, half_period)
    inp_if = np.column_stack((z_in[io1], z_in[io1 - Hs], drv_if))
    tgt_in_w46 = np.concatenate([z_in[iv6 + j * Hs, :3] for j in (4, 5, 6)], axis=1)

    best_eta: tuple[float, float] | None = None
    for eta in VAR2_KD_ETA_GRID:
        try:
            m_var = h6_core.b1_core.fit_conditional_gmm(inp_if, z_in[io1 + Hs], iw1, components=1, eta=float(eta))
            A_k, B_k, G_k, b_k, _, _ = h6_c11b._extract_k1_generic_affine_step(m_var, k_eff_in, Hs, 1.0)
            p_top3 = _rollout_linear_var2_top3(
                A_d=A_k, B_d=B_k, G_d=G_k, b_d=b_k, state_all=z_in, u_nom=u_nom,
                origins=iv6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6,
            )
            mse_v = h6_c4._cycle_equal_mse(tgt_in_w46, p_top3[:, s0:s1], ivc6, in_val)
            cand = (mse_v, -float(eta))
            if best_eta is None or cand < best_eta:
                best_eta = cand
        except h6_core.b1_core.NumericalFailure:
            continue
    assert best_eta is not None
    sel_eta = float(-best_eta[1])

    # Final fit on exact shared fin_fit_sl and verify top-3 alignment with PCAChart
    fin_sl = slice(int(edges[int(fin_fit[0])]), int(edges[int(fin_fit[1])]))
    chart_fin_3 = h6_core.b1_core.PCAChart.fit(y[fin_sl])
    chart_fin_k = fit_top_k_pca_chart(y[fin_sl], k_dim=int(k_dim))
    k_eff_fin = int(chart_fin_k["k"])
    z_fin = transform_top_k_pca(chart_fin_k, y)
    x_fin_3 = chart_fin_3.transform(y)
    max_top3_diff = float(np.max(np.abs(z_fin[:, :3] - x_fin_3)))
    if max_top3_diff > 1e-8:
        raise h6_core.H6Failure(f"kD PCA top-3 mismatch vs PCAChart ({max_top3_diff:.3e})", "model_contract_error")

    fo1, _, fw1 = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=2 * Hs, min_origin=min_origin)
    drv_ff = h6_c11b.driver_features_step(u_nom, fo1, Hs, first_frame, half_period)
    inp_ff = np.column_stack((z_fin[fo1], z_fin[fo1 - Hs], drv_ff))
    m_fin = h6_core.b1_core.fit_conditional_gmm(inp_ff, z_fin[fo1 + Hs], fw1, components=1, eta=sel_eta)
    A_f, B_f, G_f, b_f, _, rho_f = h6_c11b._extract_k1_generic_affine_step(m_fin, k_eff_fin, Hs, 1.0)

    test_origins, test_cids, _ = h6_c11b.enumerate_common_8h_origins_step(edges, fin_tst, Hs)
    pred_top3_24 = _rollout_linear_var2_top3(
        A_d=A_f, B_d=B_f, G_d=G_f, b_d=b_f, state_all=z_fin, u_nom=u_nom,
        origins=test_origins, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS,
    )
    tgt_24 = np.concatenate([x_fin_3[test_origins + (j + 1) * Hs] for j in range(h6_late.STRESS_STEPS)], axis=1)
    scores = h6_c8.score_deterministic_windows(pred_24=pred_top3_24, tgt_24=tgt_24, cids=test_cids, cycle_range=fin_tst)
    return {
        "k_requested": int(k_dim),
        "k_effective": k_eff_fin,
        "pca_k_ev_fit": float(chart_fin_k["pca_ev"]),
        "selected_eta": sel_eta,
        "rho_companion": float(rho_f),
        "max_top3_align_diff": max_top3_diff,
        "scores": scores,
    }


def run_randi_subspace_diagnostic(
    *,
    limit: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run RawRandi clean14 subspace capacity diagnostic: d_h in {3, 8} + VAR2_raw_kD (k=3,6,12,24)."""
    lock = frozen_protocol_descriptor()
    entries = h6_c15.list_raw_randi_candidates(stratum="clean14")
    if limit is not None:
        entries = entries[: int(limit)]

    tasks_dh3: dict[str, Any] = {}
    tasks_dh8: dict[str, Any] = {}
    kd_tasks: dict[str, Any] = {}
    t_start = time.time()

    for i, entry in enumerate(entries, 1):
        t0 = time.time()
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="valid_pulse")
        rid = str(rec["record_id"])
        print(f"[C16-RandiSubspace {i}/{len(entries)}] id={rid} C={rec['channels']} blocks={rec['n_cycles']}...", flush=True)
        tasks_dh3.update(h6_c15.evaluate_record_folds(rec, d_h=3))
        tasks_dh8.update(h6_c15.evaluate_record_folds(rec, d_h=8))
        for fold in h6_c15.OUTER_FOLDS_C15:
            fs = h6_c15.build_fold_spec(fold, int(rec["n_cycles"]))
            tk = f"{rid}_fold_{fold}"
            kd_tasks[tk] = {
                f"VAR2_raw_{k}D": evaluate_var2_kd_on_top3(rec=rec, fold_spec=fs, k_dim=int(k))
                for k in VAR2_KD_LIST
            }
        print(f"   done id={rid} in {time.time() - t0:.1f}s", flush=True)
        del rec
        gc.collect()

    sum3 = h6_c15.summarize_cohort_tasks(tasks_dh3)
    sum8 = h6_c15.summarize_cohort_tasks(tasks_dh8)

    # Compare d_h=8 vs d_h=3 and VAR2_raw_kD vs VAR2_raw_3D / PlainEWMA_TTT cleanly per unit
    units = sorted(sum3["per_unit"].keys(), key=lambda x: (int(x) if x.isdigit() else 9999, x))
    comp_per_unit: dict[str, Any] = {}
    for uid in units:
        ukeys = sorted(k for k in tasks_dh3 if k.startswith(f"{uid}_fold_"))
        f2 = [k for k in ukeys if k.endswith("_fold_2")]

        def _u_row(klist: Sequence[str], win: str) -> dict[str, Any]:
            r3 = sum3["per_unit"][uid]["W_46_fold_2" if (len(klist) == 1 and win == "W_46") else f"{win}_mean"]
            r8 = sum8["per_unit"][uid]["W_46_fold_2" if (len(klist) == 1 and win == "W_46") else f"{win}_mean"]
            row: dict[str, Any] = {
                "dh3_Arm1_SE": float(r3["C15_Arm1_3D_Frozen_SE"]),
                "dh3_Plain0_SE": float(r3["C15_PlainEWMA_NoAdapt_SE"]),
                "dh3_PlainTTT_SE": float(r3["C15_PlainEWMA_TTT_SE"]),
                "dh8_Plain0_SE": float(r8["C15_PlainEWMA_NoAdapt_SE"]),
                "dh8_PlainTTT_SE": float(r8["C15_PlainEWMA_TTT_SE"]),
                "dh8_minus_dh3_PlainTTT_SE": float(r8["C15_PlainEWMA_TTT_SE"] - r3["C15_PlainEWMA_TTT_SE"]),
                "Ref_VAR2_raw_3D_NLLsel_SE": float(r3["Ref_VAR2_raw_3D_SE"]),
                "zeta3": list(r3["zeta_pre"]),
                "zeta8": list(r8["zeta_pre"]),
            }
            for k_d in VAR2_KD_LIST:
                kk = f"VAR2_raw_{k_d}D"
                row[f"{kk}_SE"] = float(np.mean([kd_tasks[tk][kk]["scores"][win]["cycle_equal_summary"]["trace_S_E"] for tk in klist]))
                row[f"{kk}_Dmean"] = float(np.mean([kd_tasks[tk][kk]["scores"][win]["cycle_equal_summary"]["trace_D_mean"] for tk in klist]))
                row[f"{kk}_cen"] = float(np.mean([kd_tasks[tk][kk]["scores"][win]["cycle_equal_summary"]["trace_centered"] for tk in klist]))
                row[f"{kk}_ev"] = float(np.mean([kd_tasks[tk][kk]["pca_k_ev_fit"] for tk in klist]))
                row[f"{kk}_minus_3D_SE"] = float(row[f"{kk}_SE"] - row["VAR2_raw_3D_SE"])
            row["dh8_PlainTTT_minus_VAR2_raw_3D_W46sel"] = float(row["dh8_PlainTTT_SE"] - row["VAR2_raw_3D_SE"])
            row["dh3_PlainTTT_minus_VAR2_raw_3D_W46sel"] = float(row["dh3_PlainTTT_SE"] - row["VAR2_raw_3D_SE"])
            return row

        comp_per_unit[uid] = {
            "W_46_mean": _u_row(ukeys, "W_46"),
            "W_46_fold_2": _u_row(f2, "W_46") if f2 else None,
            "W_68_mean": _u_row(ukeys, "W_68"),
        }

    # Aggregate comparative summary
    agg_comp: dict[str, Any] = {}
    for sp in ("W_46_mean", "W_46_fold_2", "W_68_mean"):
        rows = [comp_per_unit[u][sp] for u in units if comp_per_unit[u][sp] is not None]
        if not rows:
            continue
        sp_sec: dict[str, Any] = {
            "med_SE": {
                "dh3_Arm1": float(np.median([r["dh3_Arm1_SE"] for r in rows])),
                "dh3_PlainTTT": float(np.median([r["dh3_PlainTTT_SE"] for r in rows])),
                "dh8_Plain0": float(np.median([r["dh8_Plain0_SE"] for r in rows])),
                "dh8_PlainTTT": float(np.median([r["dh8_PlainTTT_SE"] for r in rows])),
                "VAR2_3D_NLL": float(np.median([r["Ref_VAR2_raw_3D_NLLsel_SE"] for r in rows])),
                **{f"VAR2_{k}D_W46sel": float(np.median([r[f"VAR2_raw_{k}D_SE"] for r in rows])) for k in VAR2_KD_LIST},
            },
            "mean_SE": {
                "dh3_Arm1": float(np.mean([r["dh3_Arm1_SE"] for r in rows])),
                "dh3_PlainTTT": float(np.mean([r["dh3_PlainTTT_SE"] for r in rows])),
                "dh8_Plain0": float(np.mean([r["dh8_Plain0_SE"] for r in rows])),
                "dh8_PlainTTT": float(np.mean([r["dh8_PlainTTT_SE"] for r in rows])),
                "VAR2_3D_NLL": float(np.mean([r["Ref_VAR2_raw_3D_NLLsel_SE"] for r in rows])),
                **{f"VAR2_{k}D_W46sel": float(np.mean([r[f"VAR2_raw_{k}D_SE"] for r in rows])) for k in VAR2_KD_LIST},
            },
            "contrasts": {},
        }
        for cname, lhs_k, rhs_k in (
            ("dh8_PlainTTT__minus__dh3_PlainTTT", "dh8_PlainTTT_SE", "dh3_PlainTTT_SE"),
            ("dh8_PlainTTT__minus__dh3_Arm1", "dh8_PlainTTT_SE", "dh3_Arm1_SE"),
            ("VAR2_6D__minus__VAR2_3D", "VAR2_raw_6D_SE", "VAR2_raw_3D_SE"),
            ("VAR2_12D__minus__VAR2_3D", "VAR2_raw_12D_SE", "VAR2_raw_3D_SE"),
            ("VAR2_24D__minus__VAR2_3D", "VAR2_raw_24D_SE", "VAR2_raw_3D_SE"),
            ("dh3_PlainTTT__minus__VAR2_3D_W46sel", "dh3_PlainTTT_SE", "VAR2_raw_3D_SE"),
            ("dh8_PlainTTT__minus__VAR2_3D_W46sel", "dh8_PlainTTT_SE", "VAR2_raw_3D_SE"),
            ("dh8_PlainTTT__minus__VAR2_6D_W46sel", "dh8_PlainTTT_SE", "VAR2_raw_6D_SE"),
        ):
            deltas = np.array([float(r[lhs_k] - r[rhs_k]) for r in rows], dtype=np.float64)
            bases = np.array([float(r[rhs_k]) for r in rows], dtype=np.float64)
            rel = 100.0 * deltas / np.maximum(bases, 1e-12)
            sp_sec["contrasts"][cname] = {
                "wins": int(np.count_nonzero(deltas < 0.0)),
                "total": int(deltas.size),
                "mean_delta_SE": float(np.mean(deltas)),
                "median_delta_SE": float(np.median(deltas)),
                "mean_rel_pct": float(np.mean(rel)),
                "median_rel_pct": float(np.median(rel)),
                "worst_delta_SE": float(np.max(deltas)),
            }
        agg_comp[sp] = sp_sec

    out_p = Path(output_path) if output_path is not None else (DEFAULT_OUT_DIR / "c16_batch2_randi_subspace_diag.json")
    payload = {
        "schema": "omp.long_cohort_batch2.h6_c16_randi_subspace.v1",
        "status": "ok",
        "protocol_lock": lock,
        "elapsed_s": float(time.time() - t_start),
        "n_units": len(units),
        "comparison_summary": agg_comp,
        "comparison_per_unit": comp_per_unit,
        "summary_dh3": sum3["aggregate"],
        "summary_dh8": sum8["aggregate"],
        "tasks_dh3": tasks_dh3,
        "tasks_dh8": tasks_dh8,
        "kd_tasks": kd_tasks,
    }
    out_p.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n=== C16 RawRandi clean14 Subspace Diagnostic (n={len(units)}) ===", flush=True)
    for sp in ("W_46_mean", "W_46_fold_2"):
        if sp not in agg_comp:
            continue
        sec = agg_comp[sp]
        print(f"  [{sp}] med_SE={ {k: round(v, 4) for k, v in sec['med_SE'].items()} }", flush=True)
        print(f"  [{sp}] mean_SE={ {k: round(v, 4) for k, v in sec['mean_SE'].items()} }", flush=True)
        for ck, st in sec["contrasts"].items():
            print(
                f"    {ck:40s}: win={st['wins']:2d}/{st['total']:2d} | mean={st['mean_delta_SE']:+.4f} ({st['mean_rel_pct']:+.2f}%) | "
                f"med={st['median_delta_SE']:+.4f} ({st['median_rel_pct']:+.2f}%) | worst={st['worst_delta_SE']:+.4f}",
                flush=True,
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="H6-C16 Batch 2 Long-Cohort Validation & Subspace Diagnostics")
    parser.add_argument("--stage", choices=("nichols2017", "venkatachalam2024", "randi_subspace", "all"), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.stage in ("nichols2017", "all"):
        run_hf_origin_batch2(origin="Nichols2017", limit=args.limit, output_path=args.output if args.stage != "all" else None)
    if args.stage in ("venkatachalam2024", "all"):
        run_hf_origin_batch2(origin="Venkatachalam2024", limit=args.limit, output_path=args.output if args.stage != "all" else None)
    if args.stage in ("randi_subspace", "all"):
        run_randi_subspace_diagnostic(limit=args.limit, output_path=args.output if args.stage != "all" else None)


if __name__ == "__main__":
    main()
