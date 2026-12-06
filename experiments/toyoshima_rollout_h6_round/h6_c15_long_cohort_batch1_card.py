"""H6-C15: Analytical External Validation — Batch 1 on Long-Trajectory C. elegans Cohorts.

Evaluates the simplified H6 synthesis established in C13 (3x2 Gate x TTT factorial) and
C14 (Causal Bias vs Fast-Weight TTT) on two complementary non-Toyoshima >=1800 s cohorts
using physical 5.0 s macro steps (H_step = round(5.0 * rate_hz)), 60 s blocks, and strictly
non-periodic (half_period = inf) driver encoding when periodic salt waves are absent:

  Track 1A — RawRandi_PumpProbe (exported_data/, 2.0 Hz, H_step=10, block=120 frames):
    * 100% strictly causal from UNTOUCHED raw fluorescence (*_gcamp.txt), ZERO upstream
      whole-trace normalization/resampling. Channels screened strictly on Fold-1 inner.fit
      [0, 720) frames (finite, non-constant, within [0, 200]); rare out-of-range spikes
      after fit handled via causal point-wise [0, 200] clip (+ causal LOCF if nonfinite).
    * Supports both exogenous optogenetic envelope u_opto(t) ("valid_pulse") and autonomous
      u=0 ("none") ablation.

  Track 1B — HF_Kaplan2020 (c_elegans_hf/, n=19, 3.003 Hz, H_step=15, block=180 frames):
    * 30-block (1800 s) autonomous recordings matching Toyoshima duration and 3D PCA
      variance (~0.76), spanning 3 genetic perturbation groups (MNhisCl_RIShisCl,
      RIShisCl, SMDhisCl_RIShisCl).
    * Explicitly flags upstream HuggingFace global per-channel z-scoring / 0.333s resampling
      (while noting fit-only PCAChart standardization cancels arbitrary channel affine scaling).

Arms evaluated per task (strictly shared fit-only backbones & inner.val SelfZ selection):
  1. C15_Arm1_3D_Frozen          (3D raw+Huber base blend, no SelfZ, no adaptation)
  2. C15_FixedGate_NoAdapt_Arm2  (SelfZ frozen, fixed cal gate)
  3. C15_PlainEWMA_NoAdapt       (SelfZ frozen, causal PlainEWMA alpha/zeta gate, W=0)
  4. C15_FixedGate_Bias          (Fixed gate + Track-B inner.val scalar bias k=[1])
  5. C15_FixedGate_TTT           (Fixed gate + Track-B inner.val FastWeightTTT)
  6. C15_PlainEWMA_Bias          (PlainEWMA gate + Track-B inner.val scalar bias k=[1])
  7. C15_PlainEWMA_TTT           (PlainEWMA gate + Track-B inner.val FastWeightTTT)
  + Strong linear references: Ref_VAR2_raw_3D, C5_VAR2_h29_orig, Arm4_fullY_lagY_Ridge.
"""
from __future__ import annotations

import argparse
import csv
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
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c12_inphase_structural_ttt_card as h6_c12
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_c14_bias_vs_ttt_card as h6_c14
import h6_late_path_replication_card as h6_late

DRIVE_ROOT = REPO_ROOT.parent
EXPORTED_RANDI_DIR = DRIVE_ROOT / "exported_data"
RANDI_LADDER_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_randi"
HF_LADDER_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_hf"

DEFAULT_OUT_DIR = ROUND_DIR

ARM_ORDER_C15 = (
    "C15_Arm1_3D_Frozen",
    "C15_FixedGate_NoAdapt_Arm2",
    "C15_PlainEWMA_NoAdapt",
    "C15_FixedGate_Bias",
    "C15_FixedGate_TTT",
    "C15_PlainEWMA_Bias",
    "C15_PlainEWMA_TTT",
)

REF_ORDER_C15 = ("Ref_VAR2_raw_3D", "C5_VAR2_h29_orig", "Arm4_fullY_lagY_Ridge")

RANDI_PULSE_LEVELS = (3.0, 1.5, 0.75)
RANDI_PULSE_WIDTHS = (10, 10, 10)
RANDI_VALID_MIN = 0.0
RANDI_VALID_MAX = 200.0
MIN_DURATION_S = 1800.0
OUTER_FOLDS_C15 = (1, 2)


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return deterministic JSON descriptor + SHA256 lock for C15 Batch 1."""
    spec = {
        "schema": "omp.long_cohort_batch1.h6_c15_protocol.v1",
        "c13_protocol_sha256": h6_c13.frozen_protocol_descriptor()["protocol_sha256"],
        "c14_protocol_sha256": h6_c14.frozen_protocol_descriptor()["protocol_sha256"],
        "macro_step_rule": "round(5.0 * rate_hz)",
        "block_len_rule": "compute_nominal_cycle_frames(rate_hz) == floor(60 * rate_hz + 0.5)",
        "driver_harmonics": "disabled (half_period=inf)",
        "outer_folds": {
            "fold_1": {"inner": [[0, 6], [6, 8], [8, 10]], "final": [[0, 8], [8, 10], [10, 12]]},
            "fold_2": {"inner": [[0, 8], [8, 10], [10, 12]], "final": [[0, 10], [10, 12], [12, "n_blocks"]]},
        },
        "arms": list(ARM_ORDER_C15),
        "refs": list(REF_ORDER_C15),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def build_uniform_block_edges(n_frames: int, rate_hz: float) -> tuple[int, int, np.ndarray]:
    """Build uniform 60 s macro-block edges starting after warmup block_frames + H_step."""
    Hs = h6_c11b.physical_step_frames(float(rate_hz))
    block_frames = h6_c2.compute_nominal_cycle_frames(float(rate_hz))
    offset = int(block_frames) + int(Hs)
    n_blocks = (int(n_frames) - offset) // int(block_frames)
    if n_blocks < 14:
        raise h6_core.H6Failure(
            f"too few 60s blocks ({n_blocks}) after warmup offset={offset} for 12-block fit/cal/val + >=2-block test",
            "support_failure",
        )
    edges = offset + np.arange(0, (n_blocks + 1) * int(block_frames), int(block_frames), dtype=np.int64)
    return Hs, block_frames, edges


def build_fold_spec(fold: int, n_blocks: int) -> dict[str, Any]:
    """Construct strict causal Fold 1 / Fold 2 splits without exposing outer test blocks."""
    f = int(fold)
    if f == 1:
        return {
            "inner": {"fit_cycles": [0, 6], "calibration_cycles": [6, 8], "validation_cycles": [8, 10]},
            "final": {"fit_cycles": [0, 8], "calibration_cycles": [8, 10], "test_cycles": [10, 12]},
        }
    if f == 2:
        if int(n_blocks) <= 12:
            raise h6_core.H6Failure(f"Fold 2 requires >12 blocks, got {n_blocks}", "support_failure")
        return {
            "inner": {"fit_cycles": [0, 8], "calibration_cycles": [8, 10], "validation_cycles": [10, 12]},
            "final": {"fit_cycles": [0, 10], "calibration_cycles": [10, 12], "test_cycles": [12, int(n_blocks)]},
        }
    raise ValueError(f"Unsupported fold: {fold}")


# --------------------------------------------------------------------------------------
# 1. Causal Cohort Loaders
# --------------------------------------------------------------------------------------
def build_causal_raw_randi_record(
    *,
    raw_gcamp: np.ndarray,
    stim_targets: np.ndarray,
    stim_starts: np.ndarray,
    sample_id: str,
    rate_hz: float = 2.0,
    opto_mode: str = "valid_pulse",
    screen_blocks: int = 6,
    valid_min: float = RANDI_VALID_MIN,
    valid_max: float = RANDI_VALID_MAX,
) -> dict[str, Any]:
    """Build strictly causal raw Randi record screened ONLY on first `screen_blocks` blocks.

    Channels are included iff across [0, screen_blocks * block_frames) every sample is finite,
    within [valid_min, valid_max], and has std > 1e-6. Zero future channel stats are used.
    After the screening prefix, any nonfinite entry uses strictly causal LOCF and values
    outside [valid_min, valid_max] are point-wise clipped causally without peeking ahead.
    """
    raw = np.asarray(raw_gcamp, dtype=np.float64)
    if raw.ndim != 2:
        raise h6_core.H6Failure("raw_gcamp must be 2D (T, C)", "invalid_shape")
    T, C_raw = raw.shape
    Hs, block_frames, edges = build_uniform_block_edges(T, float(rate_hz))
    screen_end = int(edges[int(screen_blocks)])

    prefix = raw[:screen_end]
    prefix_valid = np.isfinite(prefix) & (prefix >= float(valid_min)) & (prefix <= float(valid_max))
    prefix_sd = np.std(np.where(prefix_valid, prefix, 0.0), axis=0)
    kept_mask = prefix_valid.all(axis=0) & (prefix_sd > 1e-6)
    n_kept = int(np.count_nonzero(kept_mask))
    if n_kept < 5:
        raise h6_core.H6Failure(f"only {n_kept} valid fit-prefix channels in {sample_id}", "support_failure")

    sub = raw[:, kept_mask].copy()
    nan_post_count = int(np.count_nonzero(~np.isfinite(sub[screen_end:])))
    if nan_post_count > 0:
        for ch in range(sub.shape[1]):
            prev_val = float(sub[screen_end - 1, ch])
            for t in range(screen_end, T):
                v = float(sub[t, ch])
                if math.isfinite(v):
                    prev_val = v
                else:
                    sub[t, ch] = prev_val

    raw_post = sub[screen_end:]
    post_below = int(np.count_nonzero(raw_post < float(valid_min)))
    post_above = int(np.count_nonzero(raw_post > float(valid_max)))
    raw_post_min = float(np.min(raw_post)) if raw_post.size else 0.0
    raw_post_max = float(np.max(raw_post)) if raw_post.size else 0.0
    y_clean = np.clip(sub, float(valid_min), float(valid_max))

    u_nom = np.zeros(T, dtype=np.float64)
    pulse = np.repeat(np.asarray(RANDI_PULSE_LEVELS, dtype=np.float64), np.asarray(RANDI_PULSE_WIDTHS, dtype=np.int64))
    targs = np.atleast_1d(np.asarray(stim_targets, dtype=np.int64)) if np.asarray(stim_targets).size else np.empty(0, dtype=np.int64)
    starts = np.atleast_1d(np.asarray(stim_starts, dtype=np.int64)) if np.asarray(stim_starts).size else np.empty(0, dtype=np.int64)
    if targs.shape != starts.shape:
        raise h6_core.H6Failure("stim targets and starts length mismatch", "invalid_shape")
    valid_stim_count = 0
    valid_stim_kept_count = 0
    kept_indices = np.flatnonzero(kept_mask)
    kept_set = {int(c) for c in kept_indices.tolist()}
    for tgt, st in zip(targs.tolist(), starts.tolist()):
        if 0 <= tgt < C_raw and 0 <= st < T:
            valid_stim_count += 1
            if tgt in kept_set:
                valid_stim_kept_count += 1
            if opto_mode == "valid_pulse":
                end = min(T, st + int(pulse.size))
                u_nom[st:end] = np.maximum(u_nom[st:end], pulse[: end - st])
            elif opto_mode != "none":
                raise ValueError(f"Unsupported opto_mode: {opto_mode}")

    n_clipped_post = post_below + post_above
    post_elem_count = max(int(raw_post.size), 1)
    frame_ok_post = float(np.mean((raw_post >= float(valid_min)) & (raw_post <= float(valid_max)))) if raw_post.size else 1.0
    if post_below == 0 and post_above == 0 and nan_post_count == 0:
        clip_stratum = "zero_outlier"
    elif float(n_clipped_post) / float(post_elem_count) <= 0.002:
        clip_stratum = "rare_clipped"
    else:
        clip_stratum = "frequent_clipped"

    return {
        "record_id": str(sample_id),
        "y": np.ascontiguousarray(y_clean, dtype=np.float64),
        "u_nom": np.ascontiguousarray(u_nom, dtype=np.float64),
        "edges": edges,
        "first_frame": 0.0,
        "half_period": math.inf,
        "rate_hz": float(rate_hz),
        "H_step": int(Hs),
        "cycle_frames": int(block_frames),
        "n_cycles": int(edges.size - 1),
        "channels": int(n_kept),
        "raw_channels": int(C_raw),
        "kept_channel_mask": kept_mask,
        "cohort_meta": {
            "cohort": "RawRandi_PumpProbe",
            "upstream_normalization": "none_raw_exported_gcamp_txt",
            "opto_mode": str(opto_mode),
            "opto_total_events": int(targs.size),
            "opto_valid_events": int(valid_stim_count),
            "opto_valid_in_kept_events": int(valid_stim_kept_count),
            "screen_blocks": int(screen_blocks),
            "screen_frames": int(screen_end),
            "post_screen_nan_locf_count": int(nan_post_count),
            "post_screen_below_min_count": int(post_below),
            "post_screen_above_max_count": int(post_above),
            "post_screen_elem_valid_frac": float(frame_ok_post),
            "post_screen_raw_min": float(raw_post_min),
            "post_screen_raw_max": float(raw_post_max),
            "clip_stratum": clip_stratum,
        },
    }


def list_raw_randi_candidates(
    *,
    stratum: str = "clean14",
    min_duration_s: float = MIN_DURATION_S,
) -> list[dict[str, Any]]:
    """List >=min_duration_s raw Randi recordings matching requested pre-specified stratum."""
    man_path = RANDI_LADDER_ROOT / "manifest.csv"
    with man_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: list[dict[str, Any]] = []
    for r in rows:
        T = int(r["frame_count"])
        hz = float(r["rate_hz"])
        dur = float(T) / float(hz)
        if dur < float(min_duration_s):
            continue
        sid = str(r["source_recording_id"])
        gp = Path(r["source_path"])
        if not gp.is_file():
            gp = EXPORTED_RANDI_DIR / f"{sid}_gcamp.txt"
        sn_p = gp.with_name(f"{sid}_stim_neurons.txt")
        sv_p = gp.with_name(f"{sid}_stim_volume_i.txt")
        raw = np.loadtxt(gp, dtype=np.float64)
        _, block_frames, edges = build_uniform_block_edges(raw.shape[0], hz)
        screen_end = int(edges[6])
        prefix = raw[:screen_end]
        pf = np.isfinite(prefix) & (prefix >= RANDI_VALID_MIN) & (prefix <= RANDI_VALID_MAX)
        sd = np.std(np.where(pf, prefix, 0.0), axis=0)
        kept = pf.all(axis=0) & (sd > 1e-6)
        post = raw[screen_end:, kept] if kept.any() else raw[screen_end:]
        ok_post_frames = float(np.mean(np.all((post >= RANDI_VALID_MIN) & (post <= RANDI_VALID_MAX) & np.isfinite(post), axis=1)))
        elem_ok_post = float(np.mean((post >= RANDI_VALID_MIN) & (post <= RANDI_VALID_MAX) & np.isfinite(post)))
        if stratum == "clean14" and ok_post_frames < 1.0:
            continue
        if stratum == "top26" and ok_post_frames < 0.985:
            continue
        if stratum not in ("clean14", "top26", "all64"):
            raise ValueError(f"Unknown randi stratum: {stratum}")
        out.append({
            "sample_id": sid,
            "subject": str(r["subject"]),
            "gcamp_path": gp,
            "stim_neurons_path": sn_p,
            "stim_starts_path": sv_p,
            "rate_hz": hz,
            "n_frames": T,
            "n_channels_raw": raw.shape[1],
            "n_channels_kept": int(np.count_nonzero(kept)),
            "post_frame_ok": ok_post_frames,
            "post_elem_ok": elem_ok_post,
        })
    out.sort(key=lambda x: (int(x["sample_id"]) if x["sample_id"].isdigit() else 9999, x["sample_id"]))
    return out


def load_raw_randi_record_from_entry(entry: Mapping[str, Any], *, opto_mode: str = "valid_pulse") -> dict[str, Any]:
    raw = np.loadtxt(entry["gcamp_path"], dtype=np.float64)
    targs = np.loadtxt(entry["stim_neurons_path"], dtype=np.int64) if Path(entry["stim_neurons_path"]).is_file() else np.empty(0, dtype=np.int64)
    starts = np.loadtxt(entry["stim_starts_path"], dtype=np.int64) if Path(entry["stim_starts_path"]).is_file() else np.empty(0, dtype=np.int64)
    return build_causal_raw_randi_record(
        raw_gcamp=raw,
        stim_targets=targs,
        stim_starts=starts,
        sample_id=str(entry["sample_id"]),
        rate_hz=float(entry["rate_hz"]),
        opto_mode=opto_mode,
    )


def list_hf_origin_candidates(origin: str = "Kaplan2020") -> list[dict[str, Any]]:
    """List recordings for an origin cohort inside c_elegans_hf."""
    man_path = HF_LADDER_ROOT / "manifest.csv"
    with man_path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r["origin"]) == str(origin)]
    rows.sort(key=lambda r: (int(r["sample_id"].split("__worm")[-1]) if "__worm" in r["sample_id"] and r["sample_id"].split("__worm")[-1].isdigit() else 9999, r["sample_id"]))
    return rows


def load_hf_record_from_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Load c_elegans_hf recording formatted for H_step macro rollout (with upstream caveat)."""
    sid = str(entry["sample_id"])
    arr_ct = np.load(HF_LADDER_ROOT / "calcium" / f"{sid}.npy")
    mp = HF_LADDER_ROOT / "calcium_mask" / f"{sid}.npy"
    mask_ct = np.load(mp) if mp.is_file() else None
    y_raw = np.asarray(arr_ct.T, dtype=np.float64)
    T, C = y_raw.shape
    rate_hz = float(entry["rate_hz"])
    Hs, block_frames, edges = build_uniform_block_edges(T, rate_hz)
    screen_end = int(edges[6])

    if mask_ct is not None:
        m_tc = np.asarray(mask_ct.T, dtype=bool)
        kept = m_tc[:screen_end].all(axis=0) & np.isfinite(y_raw[:screen_end]).all(axis=0) & (np.std(y_raw[:screen_end], axis=0) > 1e-6)
    else:
        kept = np.isfinite(y_raw[:screen_end]).all(axis=0) & (np.std(y_raw[:screen_end], axis=0) > 1e-6)
    if int(np.count_nonzero(kept)) < 5:
        raise h6_core.H6Failure(f"too few valid channels in HF {sid}", "support_failure")
    y_kept = y_raw[:, kept]
    if not np.isfinite(y_kept).all():
        raise h6_core.H6Failure(f"nonfinite HF values in kept channels of {sid}", "nonfinite_data")

    src_series = str(entry.get("source_series", ""))
    subgroup = src_series.split("/")[-1].replace(".mat", "").replace("Neuron2019_Data_", "")
    return {
        "record_id": sid,
        "y": np.ascontiguousarray(y_kept, dtype=np.float64),
        "u_nom": np.zeros(T, dtype=np.float64),
        "edges": edges,
        "first_frame": 0.0,
        "half_period": math.inf,
        "rate_hz": float(rate_hz),
        "H_step": int(Hs),
        "cycle_frames": int(block_frames),
        "n_cycles": int(edges.size - 1),
        "channels": int(y_kept.shape[1]),
        "raw_channels": int(C),
        "cohort_meta": {
            "cohort": f"HF_{entry['origin']}",
            "subgroup": subgroup,
            "source_series": src_series,
            "upstream_normalization": "hf_parquet_global_zscore_plus_0.333s_resample_caveat",
            "affine_cancellation_note": "PCAChart.fit re-standardizes per channel on fit_slice only",
            "mask_fraction": 1.0 if mask_ct is None else float(np.mean(mask_ct)),
        },
    }


# --------------------------------------------------------------------------------------
# 2. Inner SelfZ Selection & Shared Evaluation (Zero Duplicate C13/C14 Logic)
# --------------------------------------------------------------------------------------
def _select_inner_selfz(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    in_b: Mapping[str, Any],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    Hs: int,
    min_origin: int,
    alpha_pre_final: float,
    d_h: int = 3,
) -> dict[str, Any]:
    """Select alpha_in_cal on inner.cal and SelfZ (c_sh_mode, lam_sh, zeta_pre) on inner.val."""
    csf_in = in_b["csf"]
    x_in, s_in, o_in = csf_in["x"], csf_in["s"], csf_in["o"]
    huber_in = csf_in["huber_x"]
    sde_raw_in, sde_hub_in = in_b["sde_raw"], in_b["sde_hub"]
    A_raw_in, B_raw_in = in_b["raw_ABGbQ"][:2]
    A_hub_in, B_hub_in = in_b["hub_ABGbQ"][:2]

    io6, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=6 * Hs, min_origin=min_origin)
    ic6, icc6, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=6 * Hs, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=6 * Hs, min_origin=min_origin)
    tgt_x_cal = np.concatenate([x_in[ic6 + j * Hs] for j in (4, 5, 6)], axis=1)
    tgt_x_val = np.concatenate([x_in[iv6 + j * Hs] for j in (4, 5, 6)], axis=1)
    s0, s1 = h6_c11b.WINDOWS["W_46"]

    cal_roll = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_nom=u_nom,
        origins=ic6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=0.0,
    )
    best_al = (1e18, 0.0)
    for al_cand in h6_c6.GATE_ALPHA_GRID:
        pred_al = (1.0 - float(al_cand)) * cal_roll["pred_raw"][:, s0:s1] + float(al_cand) * cal_roll["pred_hub"][:, s0:s1]
        mc = h6_c4._cycle_equal_mse(tgt_x_cal, pred_al, icc6, in_cal_rng)
        if mc < best_al[0] - 1e-12:
            best_al = (mc, float(al_cand))
    alpha_in_cal = float(best_al[1])

    z_fit_in = h6_c11b.fit_c11b_z_operator_step(
        y=y, u_nom=u_nom, chart=in_b["chart"], s_arr=s_in, x_arr=x_in, o_arr=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_perp=csf_in["u_perp"],
        sde_hub=sde_hub_in, sde_raw=sde_raw_in, A_raw=A_raw_in, B_raw=B_raw_in, A_hub=A_hub_in, B_hub=B_hub_in,
        edges=edges, fit_cycles=in_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, d_h=int(d_h), lam_sh_grid=h6_c12.LAM_SH_GRID_C12,
    )
    op_h_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_filt_all"]
    c_sh_modes = z_fit_in["c_sh_by_mode"]

    best_selfz: tuple[tuple[float, float, int, float], dict[str, Any]] | None = None
    for m_idx, mode in enumerate(h6_c12.C_SH_MODES_C12):
        c_map = c_sh_modes[mode]
        for lam_sh in h6_c12.LAM_SH_GRID_C12:
            C_s, C_x = c_map[float(lam_sh)]["C_sh_s"], c_map[float(lam_sh)]["C_sh_x"]
            for zeta in h6_c12.ZETA_GRID_C12:
                if float(zeta) == 0.0 and (m_idx > 0 or lam_sh != h6_c12.LAM_SH_GRID_C12[-1]):
                    continue
                roll_v = h6_c11b.rollout_c11b_macro_ode_step(
                    sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                    thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_nom=u_nom,
                    origins=iv6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6,
                    alpha_blend=alpha_pre_final, op_h=op_h_in, h_filt_all=h_filt_in,
                    C_sh_s=C_s, C_sh_x=C_x, zeta=float(zeta),
                )
                mv = h6_c4._cycle_equal_mse(tgt_x_val, roll_v["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                cand = (mv, float(zeta), m_idx, -float(lam_sh))
                if best_selfz is None or cand < (best_selfz[0][0] - 1e-12, best_selfz[0][1], best_selfz[0][2], best_selfz[0][3]):
                    best_selfz = (cand, {"c_sh_mode": str(mode), "lam_sh": float(lam_sh), "zeta_pre": float(zeta), "val_mse_selfz": float(mv)})
    assert best_selfz is not None
    sel = best_selfz[1]

    fit_ref_3d = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
    )
    d_scale_alpha_in = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    mode_sel, lam_sel, zeta_pre = sel["c_sh_mode"], float(sel["lam_sh"]), float(sel["zeta_pre"])
    C_s_sel = c_sh_modes[mode_sel][lam_sel]["C_sh_s"]
    C_x_sel = c_sh_modes[mode_sel][lam_sel]["C_sh_x"]
    fit_ref_z = h6_c11b.rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_in["thr"], alpha_hub_scalar=huber_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
        op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_in = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))

    return {
        **sel,
        "alpha_in_cal": alpha_in_cal,
        "d_scale_alpha_in": d_scale_alpha_in,
        "d_scale_zeta_in": d_scale_zeta_in,
        "z_fit_in": z_fit_in,
        "iv6": iv6,
        "ivc6": ivc6,
        "tgt_x_val": tgt_x_val,
    }


def _compute_regime_diagnostics(
    *,
    y: np.ndarray,
    fin_b: Mapping[str, Any],
    fin_fit_rng: Sequence[int],
    fin_tst_rng: Sequence[int],
    edges: np.ndarray,
    test_origins: np.ndarray,
    arm1_pred: np.ndarray,
    tgt_24: np.ndarray,
) -> dict[str, Any]:
    """Compute interpretable slow-drift, PCA explained variance, and burst diagnostics."""
    csf_fin = fin_b["csf"]
    x_fin, s_fin, o_fin = csf_fin["x"], csf_fin["s"], csf_fin["o"]
    fit_sl = slice(int(edges[int(fin_fit_rng[0])]), int(edges[int(fin_fit_rng[1])]))
    tst_sl = slice(int(edges[int(fin_tst_rng[0])]), int(edges[int(fin_tst_rng[1])]))

    # PCA variance explained on fin_fit slice
    y_fit = y[fit_sl]
    mu_y = np.mean(y_fit, axis=0, keepdims=True)
    sd_y = np.where(np.std(y_fit, axis=0) < 1e-6, 1.0, np.std(y_fit, axis=0))
    yz = (y_fit - mu_y) / sd_y
    cov_eig = np.linalg.eigvalsh((yz.T @ yz) / max(yz.shape[0], 1))
    pca3_ev = float(np.sum(np.sort(cov_eig)[::-1][:3]) / max(float(np.sum(cov_eig)), 1e-12))

    # Slow work-point drift & fast variance statistics (summary telemetry)
    o_fit_mean = np.mean(o_fin[fit_sl], axis=0)
    o_tst_mean = np.mean(o_fin[tst_sl], axis=0)
    x_tst = x_fin[tst_sl]
    o_tst = o_fin[tst_sl]
    s_tst = s_fin[tst_sl]
    var_x_tst = float(np.sum(np.var(x_tst, axis=0)))
    var_o_tst = float(np.sum(np.var(o_tst, axis=0)))
    var_s_tst = float(np.sum(np.var(s_tst, axis=0)))

    s0, s1 = h6_c11b.WINDOWS["W_46"]
    err_w46 = tgt_24[:, s0:s1] - arm1_pred[:, s0:s1]
    cen_err = err_w46 - np.mean(err_w46, axis=0, keepdims=True)
    per_origin_cen_sq = np.sum(cen_err * cen_err, axis=1)
    med_cen = max(float(np.median(per_origin_cen_sq)), 1e-8)
    b_cen_p99_over_med = float(np.quantile(per_origin_cen_sq, 0.99) / med_cen)
    top5_cen_share = float(np.sum(np.sort(per_origin_cen_sq)[-max(1, int(0.05 * per_origin_cen_sq.size)) :]) / max(float(np.sum(per_origin_cen_sq)), 1e-12))

    return {
        "pca3_ev_fit": pca3_ev,
        "init_slow_shift_norm": float(np.linalg.norm(o_tst_mean - o_fit_mean)),
        "mean_o_tst_rms": float(np.sqrt(np.mean(np.sum((o_tst - o_fit_mean[None, :]) ** 2, axis=1)))),
        "var_x_test": var_x_tst,
        "var_o_test": var_o_tst,
        "var_s_test": var_s_tst,
        "slow_var_share_test": float(var_o_tst / max(var_x_tst, 1e-12)),
        "arm1_w46_cen_p99_over_med": b_cen_p99_over_med,
        "arm1_w46_cen_top5pct_share": top5_cen_share,
    }


def evaluate_record_folds(rec: Mapping[str, Any], folds: Sequence[int] = OUTER_FOLDS_C15, *, d_h: int = 3) -> dict[str, dict[str, Any]]:
    """Run from-scratch C15 evaluation across Fold 1 & Fold 2 for one prepared record."""
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    rate_hz = float(rec["rate_hz"])
    Hs = int(rec["H_step"])
    cycle_frames = int(rec["cycle_frames"])
    min_origin = cycle_frames + Hs
    n_blocks = int(rec["n_cycles"])
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    out: dict[str, dict[str, Any]] = {}

    for fold in folds:
        fs = build_fold_spec(fold, n_blocks)
        in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
        fin_fit, fin_cal, fin_tst = list(fs["final"]["fit_cycles"]), list(fs["final"]["calibration_cycles"]), list(fs["final"]["test_cycles"])

        fit_res = h6_c11b._fit_from_scratch_backbones_and_refs(rec=rec, fold_spec=fs, H_step=Hs)
        in_b, fin_b = fit_res["in_b"], fit_res["fin_b"]
        alpha_3d = float(fit_res["alpha_3d"])
        test_origins, test_cids, refs = fit_res["test_origins"], fit_res["test_cids"], fit_res["refs"]

        # 1) Inner SelfZ selection
        sz = _select_inner_selfz(
            y=y, u_nom=u_nom, edges=edges, in_b=in_b,
            in_fit_rng=in_fit, in_cal_rng=in_cal, in_val_rng=in_val,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
            Hs=Hs, min_origin=min_origin, alpha_pre_final=alpha_3d, d_h=int(d_h),
        )
        mode_sel, lam_sel, zeta_pre = sz["c_sh_mode"], float(sz["lam_sh"]), float(sz["zeta_pre"])
        z_fit_in = sz["z_fit_in"]
        op_h_in, h_obs_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_obs_all"], z_fit_in["h_filt_all"]
        C_s_in = z_fit_in["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_s"]
        C_x_in = z_fit_in["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_x"]

        csf_in = in_b["csf"]
        x_in, s_in, o_in = csf_in["x"], csf_in["s"], csf_in["o"]
        huber_in = csf_in["huber_x"]
        c_clip_in = 3.0 * huber_in["sig_fit"]
        cal_end_in = int(edges[int(in_cal[1])])

        # Inner stream caches: TTT (bias_only=False) and CausalBias (bias_only=True)
        in_ttt_3d, in_ttt_z = h6_c14._build_stream_cache(
            sde_raw=in_b["sde_raw"], sde_hub=in_b["sde_hub"], x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_in["thr"], c_clip_s=c_clip_in, alpha_hub_scalar=huber_in["alpha"],
            alpha_pre=float(sz["alpha_in_cal"]), u_nom=u_nom, edges=edges, fit_cycles=in_fit,
            eval_origins=sz["iv6"], first_frame=first_frame, half_period=half_period,
            cycle_frames=cycle_frames, Hs=Hs, steps=6, d_scale_alpha=float(sz["d_scale_alpha_in"]),
            op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
            C_sh_s=C_s_in, C_sh_x=C_x_in, zeta_pre=zeta_pre, bias_only=False,
        )
        in_bias_3d, in_bias_z = h6_c14._build_stream_cache(
            sde_raw=in_b["sde_raw"], sde_hub=in_b["sde_hub"], x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_in["thr"], c_clip_s=c_clip_in, alpha_hub_scalar=huber_in["alpha"],
            alpha_pre=float(sz["alpha_in_cal"]), u_nom=u_nom, edges=edges, fit_cycles=in_fit,
            eval_origins=sz["iv6"], first_frame=first_frame, half_period=half_period,
            cycle_frames=cycle_frames, Hs=Hs, steps=6, d_scale_alpha=float(sz["d_scale_alpha_in"]),
            op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
            C_sh_s=C_s_in, C_sh_x=C_x_in, zeta_pre=zeta_pre, bias_only=True,
        )

        # Select Fixed Gate + TTT/Bias and PlainEWMA Gate + TTT/Bias strictly on inner.val
        sel_fix_ttt = h6_c13._select_gate_and_ttt_fair(
            alpha_mode="fixed", zeta_mode="fixed_one",
            cache_3d=in_ttt_3d, cache_z=in_ttt_z,
            iv6=sz["iv6"], ivc6=sz["ivc6"], tgt_x_val=sz["tgt_x_val"], in_val_rng=in_val,
            d_scale_alpha_in=float(sz["d_scale_alpha_in"]), d_scale_zeta_in=float(sz["d_scale_zeta_in"]),
            alpha_in_cal=float(sz["alpha_in_cal"]), zeta_pre=zeta_pre,
            cycle_frames=cycle_frames, Hs=Hs, cal_end_in=cal_end_in,
        )
        sel_ord_ttt = h6_c13._select_gate_and_ttt_fair(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma",
            cache_3d=in_ttt_3d, cache_z=in_ttt_z,
            iv6=sz["iv6"], ivc6=sz["ivc6"], tgt_x_val=sz["tgt_x_val"], in_val_rng=in_val,
            d_scale_alpha_in=float(sz["d_scale_alpha_in"]), d_scale_zeta_in=float(sz["d_scale_zeta_in"]),
            alpha_in_cal=float(sz["alpha_in_cal"]), zeta_pre=zeta_pre,
            cycle_frames=cycle_frames, Hs=Hs, cal_end_in=cal_end_in,
        )
        fix_gate_cfg = sel_fix_ttt["gate_cfg"]
        ord_gate_cfg = sel_ord_ttt["gate_cfg"]

        dual_bias_fix0 = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="fixed", zeta_mode="fixed_one", res_3d=in_bias_3d[0.0], res_z=in_bias_z[(0.0, 0.0)],
            eval_origins=sz["iv6"], d_scale_alpha=float(sz["d_scale_alpha_in"]), d_scale_zeta=float(sz["d_scale_zeta_in"]),
            alpha_pre=float(sz["alpha_in_cal"]), zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
            kappa_prior=float(fix_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
            kappa_zeta=float(fix_gate_cfg["kappa_zeta"]), cal_end_frame=cal_end_in,
        )
        sel_fix_bias_ttt = h6_c13._select_ttt_for_dual_policy(
            alpha_mode="fixed", zeta_mode="fixed_one", dual_noW=dual_bias_fix0, val_mse_noW=float(fix_gate_cfg["val_mse"]),
            cache_3d=in_bias_3d, cache_z=in_bias_z, iv6=sz["iv6"], ivc6=sz["ivc6"], tgt_x_val=sz["tgt_x_val"],
            in_val_rng=in_val, d_scale_alpha_in=float(sz["d_scale_alpha_in"]), d_scale_zeta_in=float(sz["d_scale_zeta_in"]),
            alpha_in_cal=float(sz["alpha_in_cal"]), zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs,
            kappa_prior=float(fix_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
            kappa_zeta=float(fix_gate_cfg["kappa_zeta"]), cal_end_in=cal_end_in,
        )
        dual_bias_ord0 = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=in_bias_3d[0.0], res_z=in_bias_z[(0.0, 0.0)],
            eval_origins=sz["iv6"], d_scale_alpha=float(sz["d_scale_alpha_in"]), d_scale_zeta=float(sz["d_scale_zeta_in"]),
            alpha_pre=float(sz["alpha_in_cal"]), zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
            kappa_prior=float(ord_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
            kappa_zeta=float(ord_gate_cfg["kappa_zeta"]), cal_end_frame=cal_end_in,
        )
        sel_ord_bias_ttt = h6_c13._select_ttt_for_dual_policy(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", dual_noW=dual_bias_ord0, val_mse_noW=float(ord_gate_cfg["val_mse"]),
            cache_3d=in_bias_3d, cache_z=in_bias_z, iv6=sz["iv6"], ivc6=sz["ivc6"], tgt_x_val=sz["tgt_x_val"],
            in_val_rng=in_val, d_scale_alpha_in=float(sz["d_scale_alpha_in"]), d_scale_zeta_in=float(sz["d_scale_zeta_in"]),
            alpha_in_cal=float(sz["alpha_in_cal"]), zeta_pre=zeta_pre, cycle_frames=cycle_frames, Hs=Hs,
            kappa_prior=float(ord_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
            kappa_zeta=float(ord_gate_cfg["kappa_zeta"]), cal_end_in=cal_end_in,
        )

        # 2) Final SelfZ & Test Evaluation
        csf_fin = fin_b["csf"]
        x_fin, s_fin, o_fin = csf_fin["x"], csf_fin["s"], csf_fin["o"]
        huber_fin = csf_fin["huber_x"]
        sde_raw_f, sde_hub_f = fin_b["sde_raw"], fin_b["sde_hub"]
        A_raw_f, B_raw_f = fin_b["raw_ABGbQ"][:2]
        A_hub_f, B_hub_f = fin_b["hub_ABGbQ"][:2]

        z_op_fin = h6_c11b.fit_c11b_z_operator_step(
            y=y, u_nom=u_nom, chart=fin_b["chart"], s_arr=s_fin, x_arr=x_fin, o_arr=o_fin,
            thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_perp=csf_fin["u_perp"],
            sde_hub=sde_hub_f, sde_raw=sde_raw_f, A_raw=A_raw_f, B_raw=B_raw_f, A_hub=A_hub_f, B_hub=B_hub_f,
            edges=edges, fit_cycles=fin_fit, first_frame=first_frame, half_period=half_period,
            cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, d_h=int(d_h), lam_sh_grid=h6_c12.LAM_SH_GRID_C12,
        )
        op_h_f, h_obs_f, h_filt_f = z_op_fin["op_h"], z_op_fin["h_obs_all"], z_op_fin["h_filt_all"]
        C_s_f = z_op_fin["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_s"]
        C_x_f = z_op_fin["c_sh_by_mode"][mode_sel][lam_sel]["C_sh_x"]

        orig_fin6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=6 * Hs, min_origin=min_origin)
        fit_ref_3d_f = h6_c11b.rollout_c11b_macro_ode_step(
            sde_raw=sde_raw_f, sde_hub=sde_hub_f, x_all=x_fin, s_all=s_fin, o_all=o_fin,
            thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_3d,
        )
        d_scale_alpha_f = float(np.mean(np.sum((fit_ref_3d_f["pred_raw"][:, s0:s1] - fit_ref_3d_f["pred_hub"][:, s0:s1]) ** 2, axis=1)))
        fit_ref_z_f = h6_c11b.rollout_c11b_macro_ode_step(
            sde_raw=sde_raw_f, sde_hub=sde_hub_f, x_all=x_fin, s_all=s_fin, o_all=o_fin,
            thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_3d,
            op_h=op_h_f, h_filt_all=h_filt_f, C_sh_s=C_s_f, C_sh_x=C_x_f, zeta=zeta_pre,
        )
        d_scale_zeta_f = float(np.mean(np.sum((fit_ref_z_f["pred_blend"][:, s0:s1] - fit_ref_3d_f["pred_blend"][:, s0:s1]) ** 2, axis=1)))
        c_clip_f = 3.0 * huber_fin["sig_fit"]
        cal_end_f = int(edges[int(fin_cal[1])])

        # Rollout Arm1 (3D frozen)
        roll_arm1 = h6_c11b.rollout_c11b_macro_ode_step(
            sde_raw=sde_raw_f, sde_hub=sde_hub_f, x_all=x_fin, s_all=s_fin, o_all=o_fin,
            thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
        )

        # Shared W=0 branch stream + requested sparse test caches for Bias and TTT
        ttt_pairs = [(0.0, 0.0), (float(sel_fix_ttt["ttt_cfg"]["eta_s"]), float(sel_fix_ttt["ttt_cfg"]["eta_h"])), (float(sel_ord_ttt["ttt_cfg"]["eta_s"]), float(sel_ord_ttt["ttt_cfg"]["eta_h"]))]
        bias_pairs = [(0.0, 0.0), (float(sel_fix_bias_ttt["eta_s"]), float(sel_fix_bias_ttt["eta_h"])), (float(sel_ord_bias_ttt["eta_s"]), float(sel_ord_bias_ttt["eta_h"]))]

        fin_ttt_3d, fin_ttt_z = h6_c14._build_stream_cache(
            sde_raw=sde_raw_f, sde_hub=sde_hub_f, x_all=x_fin, s_all=s_fin, o_all=o_fin,
            thr_x=huber_fin["thr"], c_clip_s=c_clip_f, alpha_hub_scalar=huber_fin["alpha"],
            alpha_pre=alpha_3d, u_nom=u_nom, edges=edges, fit_cycles=fin_fit, eval_origins=test_origins,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, Hs=Hs,
            steps=h6_late.STRESS_STEPS, d_scale_alpha=d_scale_alpha_f,
            op_h=op_h_f, h_obs_all=h_obs_f, h_filt_all=h_filt_f,
            C_sh_s=C_s_f, C_sh_x=C_x_f, zeta_pre=zeta_pre, bias_only=False, pairs=ttt_pairs,
        )
        # Share exact W=0 base trajectories between TTT and Bias
        fin_bias_req = [(es, eh) for es, eh in set(bias_pairs) if not (es == 0.0 and eh == 0.0)]
        fin_bias_3d: dict[float, Any] = {0.0: fin_ttt_3d[0.0]}
        fin_bias_z: dict[tuple[float, float], Any] = {(0.0, 0.0): fin_ttt_z[(0.0, 0.0)]}
        if fin_bias_req:
            b3_sub, bz_sub = h6_c14._build_stream_cache(
                sde_raw=sde_raw_f, sde_hub=sde_hub_f, x_all=x_fin, s_all=s_fin, o_all=o_fin,
                thr_x=huber_fin["thr"], c_clip_s=c_clip_f, alpha_hub_scalar=huber_fin["alpha"],
                alpha_pre=alpha_3d, u_nom=u_nom, edges=edges, fit_cycles=fin_fit, eval_origins=test_origins,
                first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, Hs=Hs,
                steps=h6_late.STRESS_STEPS, d_scale_alpha=d_scale_alpha_f,
                op_h=op_h_f, h_obs_all=h_obs_f, h_filt_all=h_filt_f,
                C_sh_s=C_s_f, C_sh_x=C_x_f, zeta_pre=zeta_pre, bias_only=True, pairs=fin_bias_req,
            )
            fin_bias_3d.update(b3_sub)
            fin_bias_z.update(bz_sub)

        st_orig_f = fin_ttt_3d[0.0]["stream_context"]["stream_origins"]

        dual_fix0 = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="fixed", zeta_mode="fixed_one", res_3d=fin_ttt_3d[0.0], res_z=fin_ttt_z[(0.0, 0.0)],
            eval_origins=test_origins, d_scale_alpha=d_scale_alpha_f, d_scale_zeta=d_scale_zeta_f,
            alpha_pre=alpha_3d, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
            kappa_prior=float(fix_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
            kappa_zeta=float(fix_gate_cfg["kappa_zeta"]), cal_end_frame=cal_end_f,
        )
        dual_ord0 = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=fin_ttt_3d[0.0], res_z=fin_ttt_z[(0.0, 0.0)],
            eval_origins=test_origins, d_scale_alpha=d_scale_alpha_f, d_scale_zeta=d_scale_zeta_f,
            alpha_pre=alpha_3d, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
            kappa_prior=float(ord_gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
            kappa_zeta=float(ord_gate_cfg["kappa_zeta"]), cal_end_frame=cal_end_f,
        )

        def _eval_adapted(alpha_mode: str, zeta_mode: str, gate_cfg: Mapping[str, Any], adapt_cfg: Mapping[str, Any], dual0: Mapping[str, Any], c3d: Mapping[float, Any], cz: Mapping[tuple[float, float], Any]) -> dict[str, Any]:
            es, eh, kb = float(adapt_cfg["eta_s"]), float(adapt_cfg["eta_h"]), float(adapt_cfg["kappa_beta"])
            if es == 0.0 and eh == 0.0:
                return {"pred_blend": dual0["pred_blend"], "beta_ttt_u": np.zeros(test_origins.size, dtype=np.float64)}
            dw = h6_c13.evaluate_decoupled_dual_gate_step(
                alpha_mode=alpha_mode, zeta_mode=zeta_mode, res_3d=c3d[es], res_z=cz[(es, eh)],
                eval_origins=test_origins, d_scale_alpha=d_scale_alpha_f, d_scale_zeta=d_scale_zeta_f,
                alpha_pre=alpha_3d, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
                kappa_prior=float(gate_cfg["kappa_prior"]), gamma_surp_alpha=0.0,
                kappa_zeta=float(gate_cfg["kappa_zeta"]), cal_end_frame=cal_end_f,
            )
            return h6_c13.apply_common_causal_beta_gate_step(
                dual_noW=dual0, dual_withW=dw, stream_origins=st_orig_f, eval_origins=test_origins,
                cycle_frames=cycle_frames, H_step=Hs, kappa_beta=kb,
            )

        out_fix_bias = _eval_adapted("fixed", "fixed_one", fix_gate_cfg, sel_fix_bias_ttt, dual_fix0, fin_bias_3d, fin_bias_z)
        out_fix_ttt = _eval_adapted("fixed", "fixed_one", fix_gate_cfg, sel_fix_ttt["ttt_cfg"], dual_fix0, fin_ttt_3d, fin_ttt_z)
        out_ord_bias = _eval_adapted("plain_ewma", "plain_ewma", ord_gate_cfg, sel_ord_bias_ttt, dual_ord0, fin_bias_3d, fin_bias_z)
        out_ord_ttt = _eval_adapted("plain_ewma", "plain_ewma", ord_gate_cfg, sel_ord_ttt["ttt_cfg"], dual_ord0, fin_ttt_3d, fin_ttt_z)

        tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * Hs] for j in range(h6_late.STRESS_STEPS)], axis=1)

        def _score(pred_24: np.ndarray) -> dict[str, Any]:
            return h6_c8.score_deterministic_windows(pred_24=pred_24, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst)

        arms = {
            "C15_Arm1_3D_Frozen": _score(roll_arm1["pred_blend"]),
            "C15_FixedGate_NoAdapt_Arm2": _score(dual_fix0["pred_blend"]),
            "C15_PlainEWMA_NoAdapt": _score(dual_ord0["pred_blend"]),
            "C15_FixedGate_Bias": _score(out_fix_bias["pred_blend"]),
            "C15_FixedGate_TTT": _score(out_fix_ttt["pred_blend"]),
            "C15_PlainEWMA_Bias": _score(out_ord_bias["pred_blend"]),
            "C15_PlainEWMA_TTT": _score(out_ord_ttt["pred_blend"]),
        }

        cycle_keys = [str(c) for c in range(int(fin_tst[0]), int(fin_tst[1]))]
        contrasts: dict[str, dict[str, Any]] = {"W_46": {}, "W_68": {}}
        pair_specs = (
            ("C15_FixedGate_NoAdapt_Arm2", "C15_Arm1_3D_Frozen"),
            ("C15_PlainEWMA_NoAdapt", "C15_Arm1_3D_Frozen"),
            ("C15_PlainEWMA_NoAdapt", "C15_FixedGate_NoAdapt_Arm2"),
            ("C15_FixedGate_Bias", "C15_FixedGate_NoAdapt_Arm2"),
            ("C15_FixedGate_TTT", "C15_FixedGate_NoAdapt_Arm2"),
            ("C15_FixedGate_TTT", "C15_FixedGate_Bias"),
            ("C15_PlainEWMA_Bias", "C15_PlainEWMA_NoAdapt"),
            ("C15_PlainEWMA_TTT", "C15_PlainEWMA_NoAdapt"),
            ("C15_PlainEWMA_TTT", "C15_PlainEWMA_Bias"),
            ("C15_PlainEWMA_TTT", "C15_FixedGate_TTT"),
            ("C15_PlainEWMA_TTT", "C15_Arm1_3D_Frozen"),
            ("C15_FixedGate_TTT", "C15_Arm1_3D_Frozen"),
        )
        for w in ("W_46", "W_68"):
            for lhs, rhs in pair_specs:
                contrasts[w][f"{lhs}__minus__{rhs}"] = h6_c8._paired_det_diff(arms[lhs][w], arms[rhs][w], cycle_keys)
            for a_best in ("C15_FixedGate_NoAdapt_Arm2", "C15_FixedGate_TTT", "C15_PlainEWMA_Bias", "C15_PlainEWMA_TTT"):
                for rname, rpayload in refs.items():
                    if w in rpayload:
                        contrasts[w][f"{a_best}__minus__{rname}"] = h6_c8._paired_det_diff(arms[a_best][w], rpayload[w], cycle_keys)

        diag = _compute_regime_diagnostics(
            y=y, fin_b=fin_b, fin_fit_rng=fin_fit, fin_tst_rng=fin_tst,
            edges=edges, test_origins=test_origins, arm1_pred=roll_arm1["pred_blend"], tgt_24=tgt_x_24,
        )

        key = f"{rec['record_id']}_fold_{fold}"
        out[key] = {
            "record_id": str(rec["record_id"]),
            "fold": int(fold),
            "rate_hz": rate_hz,
            "H_step": Hs,
            "cycle_frames": cycle_frames,
            "n_blocks_total": n_blocks,
            "channels_kept": int(rec["channels"]),
            "raw_channels": int(rec["raw_channels"]),
            "test_cycles": fin_tst,
            "test_origin_count": int(test_origins.size),
            "cohort_meta": dict(rec["cohort_meta"]),
            "backbone_cfg": fit_res["backbone_cfg"],
            "frozen_alpha_3d": alpha_3d,
            "shared_selfz": {
                "c_sh_mode": mode_sel,
                "lam_sh": lam_sel,
                "zeta_pre": zeta_pre,
                "alpha_in_cal": float(sz["alpha_in_cal"]),
                "val_mse_selfz": float(sz["val_mse_selfz"]),
            },
            "selection": {
                "fixed_gate_cfg": fix_gate_cfg,
                "fixed_bias": sel_fix_bias_ttt,
                "fixed_ttt": sel_fix_ttt["ttt_cfg"],
                "plain_ewma_gate_cfg": ord_gate_cfg,
                "plain_ewma_bias": sel_ord_bias_ttt,
                "plain_ewma_ttt": sel_ord_ttt["ttt_cfg"],
            },
            "online_stats": {
                "plain_ewma_alpha_3d_mean": float(np.mean(dual_ord0["alpha_3d_eval"])),
                "plain_ewma_w_zeta_mean": float(np.mean(dual_ord0["w_zeta_u"])),
                "fixed_bias_beta_mean": float(np.mean(out_fix_bias["beta_ttt_u"])),
                "fixed_ttt_beta_mean": float(np.mean(out_fix_ttt["beta_ttt_u"])),
                "plain_ewma_bias_beta_mean": float(np.mean(out_ord_bias["beta_ttt_u"])),
                "plain_ewma_ttt_beta_mean": float(np.mean(out_ord_ttt["beta_ttt_u"])),
            },
            "regime_diagnostics": diag,
            "arms": arms,
            "strong_references": refs,
            "contrasts": contrasts,
        }
        gc.collect()
    return out


# --------------------------------------------------------------------------------------
# 3. Analytical Unit & Cohort Summarizer
# --------------------------------------------------------------------------------------
def summarize_cohort_tasks(tasks: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize outcomes per recording unit (Fold mean and Fold 2 long-horizon) + cohort aggregates."""
    units = sorted({str(t["record_id"]) for t in tasks.values()}, key=lambda x: (int(x) if x.isdigit() else 9999, x))
    per_unit: dict[str, Any] = {}
    for uid in units:
        ukeys = sorted(k for k, v in tasks.items() if str(v["record_id"]) == uid)
        f2 = [k for k in ukeys if k.endswith("_fold_2")]

        def _row(klist: Sequence[str], win: str) -> dict[str, Any]:
            r: dict[str, Any] = {
                "task_keys": list(klist),
                "zeta_pre": [float(tasks[k]["shared_selfz"]["zeta_pre"]) for k in klist],
                "fixed_ttt_beta_mean": [float(tasks[k]["online_stats"]["fixed_ttt_beta_mean"]) for k in klist],
                "plain_ttt_beta_mean": [float(tasks[k]["online_stats"]["plain_ewma_ttt_beta_mean"]) for k in klist],
                "plain_bias_beta_mean": [float(tasks[k]["online_stats"]["plain_ewma_bias_beta_mean"]) for k in klist],
            }
            for a in ARM_ORDER_C15:
                r[f"{a}_SE"] = float(np.mean([tasks[k]["arms"][a][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
                r[f"{a}_Dmean"] = float(np.mean([tasks[k]["arms"][a][win]["cycle_equal_summary"]["trace_D_mean"] for k in klist]))
                r[f"{a}_cen"] = float(np.mean([tasks[k]["arms"][a][win]["cycle_equal_summary"]["trace_centered"] for k in klist]))
            for ref in REF_ORDER_C15:
                if all(ref in tasks[k]["strong_references"] and win in tasks[k]["strong_references"][ref] for k in klist):
                    r[f"{ref}_SE"] = float(np.mean([tasks[k]["strong_references"][ref][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            for ck in tasks[klist[0]]["contrasts"][win]:
                r[ck] = float(np.mean([tasks[k]["contrasts"][win][ck]["cycle_equal_delta_trace_S_E"] for k in klist]))
            return r

        t0 = tasks[ukeys[0]]
        diag_f2 = tasks[f2[0]]["regime_diagnostics"] if f2 else t0["regime_diagnostics"]
        per_unit[uid] = {
            "record_id": uid,
            "channels_kept": int(t0["channels_kept"]),
            "raw_channels": int(t0["raw_channels"]),
            "n_blocks_total": int(t0["n_blocks_total"]),
            "cohort_meta": dict(t0["cohort_meta"]),
            "regime_diagnostics_f2": dict(diag_f2),
            "W_46_mean": _row(ukeys, "W_46"),
            "W_46_fold_2": _row(f2, "W_46") if f2 else None,
            "W_68_mean": _row(ukeys, "W_68"),
            "W_68_fold_2": _row(f2, "W_68") if f2 else None,
        }

    # Aggregate contrast summary across units
    agg: dict[str, Any] = {"n_units": len(per_unit)}
    for split_key in ("W_46_mean", "W_46_fold_2", "W_68_mean", "W_68_fold_2"):
        rows = [u[split_key] for u in per_unit.values() if u[split_key] is not None]
        if not rows:
            continue
        sec: dict[str, Any] = {}
        arm_med = {a: float(np.median([r[f"{a}_SE"] for r in rows])) for a in ARM_ORDER_C15}
        sec["arm_median_SE"] = arm_med
        sec["arm_mean_SE"] = {a: float(np.mean([r[f"{a}_SE"] for r in rows])) for a in ARM_ORDER_C15}
        for ref in REF_ORDER_C15:
            if f"{ref}_SE" in rows[0]:
                sec["arm_median_SE"][ref] = float(np.median([r[f"{ref}_SE"] for r in rows]))
                sec["arm_mean_SE"][ref] = float(np.mean([r[f"{ref}_SE"] for r in rows]))
        ckeys = [k for k in rows[0] if "__minus__" in k]
        c_summary: dict[str, Any] = {}
        for ck in ckeys:
            lhs, rhs = ck.split("__minus__")
            deltas = np.array([float(r[ck]) for r in rows], dtype=np.float64)
            bases = np.array([float(r[f"{rhs}_SE"]) for r in rows], dtype=np.float64)
            rel_pct = 100.0 * deltas / np.maximum(bases, 1e-12)
            c_summary[ck] = {
                "wins": int(np.count_nonzero(deltas < 0.0)),
                "ties": int(np.count_nonzero(np.abs(deltas) <= 1e-12)),
                "total": int(deltas.size),
                "mean_delta_SE": float(np.mean(deltas)),
                "median_delta_SE": float(np.median(deltas)),
                "mean_rel_pct": float(np.mean(rel_pct)),
                "median_rel_pct": float(np.median(rel_pct)),
                "min_delta_SE": float(np.min(deltas)),
                "max_delta_SE": float(np.max(deltas)),
            }
        sec["contrasts"] = c_summary
        agg[split_key] = sec

    return {"per_unit": per_unit, "aggregate": agg}


def _print_cohort_digest(title: str, summary: Mapping[str, Any]) -> None:
    agg = summary["aggregate"]
    print(f"\n=== {title} (n_units={agg['n_units']}) ===", flush=True)
    for split_key in ("W_46_mean", "W_46_fold_2", "W_68_mean"):
        sec = agg.get(split_key)
        if not sec:
            continue
        print(f"  [{split_key}]", flush=True)
        for ck in (
            "C15_FixedGate_NoAdapt_Arm2__minus__C15_Arm1_3D_Frozen",
            "C15_PlainEWMA_NoAdapt__minus__C15_FixedGate_NoAdapt_Arm2",
            "C15_FixedGate_Bias__minus__C15_FixedGate_NoAdapt_Arm2",
            "C15_FixedGate_TTT__minus__C15_FixedGate_NoAdapt_Arm2",
            "C15_FixedGate_TTT__minus__C15_FixedGate_Bias",
            "C15_PlainEWMA_Bias__minus__C15_PlainEWMA_NoAdapt",
            "C15_PlainEWMA_TTT__minus__C15_PlainEWMA_NoAdapt",
            "C15_PlainEWMA_TTT__minus__C15_PlainEWMA_Bias",
            "C15_PlainEWMA_TTT__minus__C15_Arm1_3D_Frozen",
            "C15_FixedGate_TTT__minus__C15_Arm1_3D_Frozen",
            "C15_PlainEWMA_TTT__minus__C5_VAR2_h29_orig",
            "C15_PlainEWMA_TTT__minus__Ref_VAR2_raw_3D",
            "C15_PlainEWMA_TTT__minus__Arm4_fullY_lagY_Ridge",
        ):
            st = sec["contrasts"].get(ck)
            if st is None:
                continue
            print(
                f"    {ck:56s}: win={st['wins']:2d}/{st['total']:2d} | "
                f"mean={st['mean_delta_SE']:+.4f} ({st['mean_rel_pct']:+.2f}%) | "
                f"med={st['median_delta_SE']:+.4f} ({st['median_rel_pct']:+.2f}%) | "
                f"worst={st['max_delta_SE']:+.4f}",
                flush=True,
            )


def run_batch1_cohort(
    *,
    cohort: str,
    randi_stratum: str = "clean14",
    opto_mode: str = "valid_pulse",
    limit: int | None = None,
    ids: Sequence[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run C15 Batch 1 on either RawRandi_PumpProbe or HF_Kaplan2020."""
    lock = frozen_protocol_descriptor()
    tasks: dict[str, Any] = {}
    t_start = time.time()

    if cohort == "randi_raw":
        entries = list_raw_randi_candidates(stratum=randi_stratum)
        if ids:
            id_set = set(ids)
            entries = [e for e in entries if str(e["sample_id"]) in id_set]
        if limit is not None:
            entries = entries[: int(limit)]
        for i, entry in enumerate(entries, 1):
            t0 = time.time()
            rec = load_raw_randi_record_from_entry(entry, opto_mode=opto_mode)
            print(
                f"[C15-RawRandi {i}/{len(entries)}] id={rec['record_id']} C={rec['channels']}/{rec['raw_channels']} "
                f"blocks={rec['n_cycles']} opto={opto_mode} ({rec['cohort_meta']['opto_valid_events']} events)...",
                flush=True,
            )
            tasks.update(evaluate_record_folds(rec))
            print(f"   done id={rec['record_id']} in {time.time() - t0:.1f}s", flush=True)
            del rec
            gc.collect()
        default_out = DEFAULT_OUT_DIR / f"c15_batch1_raw_randi_{randi_stratum}_{opto_mode}.json"
    elif cohort == "kaplan2020":
        entries = list_hf_origin_candidates("Kaplan2020")
        if ids:
            id_set = set(ids)
            entries = [e for e in entries if str(e["sample_id"]) in id_set]
        if limit is not None:
            entries = entries[: int(limit)]
        for i, entry in enumerate(entries, 1):
            t0 = time.time()
            rec = load_hf_record_from_entry(entry)
            print(
                f"[C15-Kaplan2020 {i}/{len(entries)}] id={rec['record_id']} C={rec['channels']} "
                f"blocks={rec['n_cycles']} group={rec['cohort_meta']['subgroup']}...",
                flush=True,
            )
            tasks.update(evaluate_record_folds(rec))
            print(f"   done id={rec['record_id']} in {time.time() - t0:.1f}s", flush=True)
            del rec
            gc.collect()
        default_out = DEFAULT_OUT_DIR / "c15_batch1_hf_kaplan2020.json"
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")

    summary = summarize_cohort_tasks(tasks)
    out_p = Path(output_path) if output_path is not None else default_out
    payload = {
        "schema": "omp.long_cohort_batch1.h6_c15_results.v1",
        "status": "ok",
        "cohort": cohort,
        "protocol_lock": lock,
        "elapsed_s": float(time.time() - t_start),
        "summary": summary,
        "tasks": tasks,
    }
    out_p.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _print_cohort_digest(f"C15 {cohort}", summary)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="H6-C15 Batch 1 Long-Cohort Analytical Validation")
    parser.add_argument("--cohort", choices=("randi_raw", "kaplan2020", "all"), required=True)
    parser.add_argument("--randi-stratum", choices=("clean14", "top26", "all64"), default="clean14")
    parser.add_argument("--opto-mode", choices=("valid_pulse", "none"), default="valid_pulse")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.cohort == "all":
        run_batch1_cohort(cohort="randi_raw", randi_stratum=args.randi_stratum, opto_mode=args.opto_mode, limit=args.limit, ids=args.ids)
        run_batch1_cohort(cohort="kaplan2020", limit=args.limit, ids=args.ids)
    else:
        run_batch1_cohort(
            cohort=args.cohort, randi_stratum=args.randi_stratum, opto_mode=args.opto_mode,
            limit=args.limit, ids=args.ids, output_path=args.output,
        )


if __name__ == "__main__":
    main()
