"""C17: symmetric linear raw/Huber slow-fast baselines with causal PlainEWMA and bias-only adaptation."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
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
import h6_c5_ito_consistent_state_card as h6_c5
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c12_inphase_structural_ttt_card as h6_c12
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_c14_bias_vs_ttt_card as h6_c14
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_c16_long_cohort_batch2_card as h6_c16
import h6_late_path_replication_card as h6_late

DEFAULT_OUT_DIR = ROUND_DIR
DEFAULT_INDEX = ROUND_DIR / "c17_linear_slow_fast_results.json"
STRESS_STEPS = h6_late.STRESS_STEPS
WINDOW_NAMES = ("W_46", "W_68")
NEW_ARM_NAMES = ("Linear_Raw", "Linear_Huber", "Linear_FrozenBlend", "Linear_PlainEWMA", "Linear_PlainBias")
STAGEIII_GROUPS: dict[str, dict[str, Any]] = {
    "kaplan2020": {
        "source": h6_c15.DEFAULT_OUT_DIR / "c15_batch1_hf_kaplan2020.json",
        "loader": "hf",
        "origin": "Kaplan2020",
        "cohort": "HF_Kaplan2020",
        "opto_mode": None,
        "ordinal": 0,
    },
    "randi_top26_valid_pulse": {
        "source": h6_c15.DEFAULT_OUT_DIR / "c15_batch1_raw_randi_top26_valid_pulse.json",
        "loader": "randi",
        "origin": "RawRandi_top26_valid_pulse",
        "cohort": "RawRandi_top26_valid_pulse",
        "opto_mode": "valid_pulse",
        "ordinal": 1,
    },
    "randi_clean14_none": {
        "source": h6_c15.DEFAULT_OUT_DIR / "c15_batch1_raw_randi_clean14_none.json",
        "loader": "randi",
        "origin": "RawRandi_clean14_none",
        "cohort": "RawRandi_clean14_none",
        "opto_mode": "none",
        "ordinal": 2,
    },
    "nichols2017": {
        "source": h6_c16.DEFAULT_OUT_DIR / "c16_batch2_hf_nichols2017.json",
        "loader": "hf",
        "origin": "Nichols2017",
        "cohort": "HF_Nichols2017",
        "opto_mode": None,
        "ordinal": 3,
    },
    "venkatachalam2024": {
        "source": h6_c16.DEFAULT_OUT_DIR / "c16_batch2_hf_venkatachalam2024.json",
        "loader": "hf",
        "origin": "Venkatachalam2024",
        "cohort": "HF_Venkatachalam2024",
        "opto_mode": None,
        "ordinal": 4,
    },
}
TOY_C13_SOURCE = h6_c13.DEFAULT_C13_EXT_RESULTS
TOY_C14_SOURCE = h6_c14.DEFAULT_C14_EXT_RESULTS
TOY_GROUP_KEY = "toyoshima_external"


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return the frozen C17 experiment protocol and deterministic hash."""
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c17_linear_slow_fast.v1",
        "upstream_protocol_sha256": {
            "c11b": h6_c11b.frozen_protocol_descriptor()["protocol_sha256"],
            "c13": h6_c13.frozen_protocol_descriptor()["protocol_sha256"],
            "c14": h6_c14.frozen_protocol_descriptor()["protocol_sha256"],
            "c15": h6_c15.frozen_protocol_descriptor()["protocol_sha256"],
        },
        "backbone": {
            "chart": "one fit-only PCA3 chart per inner/final fit split",
            "decomposition": "C5 causal Huber x=s+o on PCA3 coordinates; no orthogonal SelfZ state",
            "branches": ["raw x", "Huber s with causal o reconstruction"],
            "transition": "independent K=1 conditional Gaussian VAR2 affine transitions; zero RBF and zero diffusion rollout",
            "eta_grid": [float(v) for v in h6_core.b1_core.ETA_GRID],
            "eta_selection": "branchwise inner.val W46 cycle-equal original-x error; Huber branch scored after s+o reconstruction",
        },
        "blend": {
            "alpha_grid": [float(v) for v in h6_c6.GATE_ALPHA_GRID],
            "alpha_selection": "W46 cycle-equal original-x error on the corresponding calibration split",
            "plain_ewma": "C13 common causal PlainEWMA alpha gate; gamma_surp=0; kappa_prior in {4,16} selected on inner.val",
            "zeta": 0.0,
        },
        "bias": {
            "implementation": "C14 stream cache + C11b causal update + C13 common beta gate",
            "feature": "constant k=[1] bias_only on the Huber s branch, eta_h=0, zeta=0",
            "eta_s_grid": [float(v) for v in h6_c12.ETA_S_GRID_C12],
            "selection": "inner.val W46 cycle-equal original-x error jointly selects eta_s and kappa_beta",
            "kappa_beta_grid": [float(v) for v in h6_c12.KAPPA_BETA_GRID_C12],
            "beta": "causal 6H prefix self-validation, prior weight 0, scale floor 0.05",
            "update": "C14/C11b forget, clip, position and rollout decay unchanged",
        },
        "cohort_protocol": {
            "stage_iii_membership": "exact record IDs from the five saved C15/C16 StageIII JSON task sets",
            "toyoshima_membership": "the 15 exposed C13/C14 external records; anesthesia strata separate",
            "folds": "both outer folds; StageIII C15 split; Toyoshima B1 split with test stop at n_cycles",
            "primary_split": "Fold 2",
            "windows": list(WINDOW_NAMES),
            "score": "cycle-equal trace_S_E = trace_D_mean + trace_centered on common 8H origins",
        },
        "comparability_limit": "Linear transition is compared against the saved nonlinear C13/C14/C15/C16 arms; their gap is an RBF+SelfZ-stack contrast, not an isolated component effect.",
        "persisted_predictions": "scores, per-cycle support, paired deltas and fitted coefficients only; no per-origin arrays",
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def _sort_ids(values: Sequence[str]) -> list[str]:
    return sorted({str(v) for v in values}, key=lambda x: (int(x) if x.isdigit() else 999999, x))


def _source_task_index(payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("saved source artifact has no task mapping")
    records: dict[str, Any] = {}
    for task in tasks.values():
        rid = str(task["record_id"])
        records[rid] = task
    return dict(tasks), _sort_ids(list(records))


def _load_raw_randi_record(sample_id: str, opto_mode: str) -> dict[str, Any]:
    manifest = h6_c15.RANDI_LADDER_ROOT / "manifest.csv"
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        row = next((r for r in csv.DictReader(handle) if str(r["source_recording_id"]) == str(sample_id)), None)
    if row is None:
        raise h6_core.H6Failure(f"RawRandi manifest has no saved record {sample_id}", "missing_manifest_record")
    gp = Path(row["source_path"])
    if not gp.is_file():
        gp = h6_c15.EXPORTED_RANDI_DIR / f"{sample_id}_gcamp.txt"
    if not gp.is_file():
        raise h6_core.H6Failure(f"missing saved RawRandi source {sample_id}", "missing_source")
    stim_targets = gp.with_name(f"{sample_id}_stim_neurons.txt")
    stim_starts = gp.with_name(f"{sample_id}_stim_volume_i.txt")
    raw = np.loadtxt(gp, dtype=np.float64)
    targets = np.loadtxt(stim_targets, dtype=np.int64) if stim_targets.is_file() else np.empty(0, dtype=np.int64)
    starts = np.loadtxt(stim_starts, dtype=np.int64) if stim_starts.is_file() else np.empty(0, dtype=np.int64)
    return h6_c15.build_causal_raw_randi_record(
        raw_gcamp=raw,
        stim_targets=targets,
        stim_starts=starts,
        sample_id=str(sample_id),
        rate_hz=float(row["rate_hz"]),
        opto_mode=str(opto_mode),
    )


def _load_stage_record(group_id: str, rid: str, config: Mapping[str, Any]) -> dict[str, Any]:
    if config["loader"] == "randi":
        return _load_raw_randi_record(rid, str(config["opto_mode"]))
    entries = h6_c15.list_hf_origin_candidates(str(config["origin"]))
    entry = next((e for e in entries if str(e["sample_id"]) == str(rid)), None)
    if entry is None:
        raise h6_core.H6Failure(f"saved record {rid} missing from HF manifest", "missing_manifest_record")
    rec = h6_c15.load_hf_record_from_entry(entry)
    rec["cohort_meta"]["c17_saved_configuration"] = str(group_id)
    return rec


def _load_toy_record(rid: str, manifest_rows: Mapping[str, Mapping[str, str]], b1_proto: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    mrow = manifest_rows[str(rid)]
    rec = h6_late.load_verified_record(str(rid), mrow, b1_proto)
    meta = {"animal_id": str(mrow["animal"]), "anesthesia": int(mrow["anesthesia"])}
    meta["cohort_role"] = "external_awake_diagnostic" if meta["anesthesia"] == 0 else "external_anesthesia_diagnostic"
    return rec, meta


def _toy_fold_spec(b1_proto: Mapping[str, Any], fold: int, n_cycles: int) -> dict[str, Any]:
    base = next(f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold))
    return {
        "inner": {
            "fit_cycles": list(base["inner"]["fit_cycles"]),
            "calibration_cycles": list(base["inner"]["calibration_cycles"]),
            "validation_cycles": list(base["inner"]["validation_cycles"]),
        },
        "final": {
            "fit_cycles": list(base["final"]["fit_cycles"]),
            "calibration_cycles": list(base["final"]["calibration_cycles"]),
            "test_cycles": [int(base["final"]["test_cycles"][0]), int(n_cycles)],
        },
    }


def _fit_chart_and_huber(rec: Mapping[str, Any], fit_rng: Sequence[int], cycle_frames: int) -> dict[str, Any]:
    y = np.asarray(rec["y"], dtype=np.float64)
    edges = np.asarray(rec["edges"], dtype=np.int64)
    fit_slice = slice(int(edges[int(fit_rng[0])]), int(edges[int(fit_rng[1])]))
    chart = h6_core.b1_core.PCAChart.fit(y[fit_slice])
    x = chart.transform(y)
    if x.ndim != 2 or x.shape[1] != 3:
        raise h6_core.H6Failure(f"C17 requires a PCA3 chart, got shape {x.shape}", "chart_dimension_mismatch")
    huber = h6_c5.compute_causal_huber_decomposition(x, fit_slice, int(cycle_frames))
    return {"chart": chart, "fit_slice": fit_slice, "x": x, "s": huber["s"], "o": huber["o"], "huber": huber}


def _disabled_rbf_model(input_dim: int) -> dict[str, Any]:
    """Exact no-RBF adapter payload; avoids constructing unused pairwise RBF features."""
    d_in = int(input_dim)
    return {
        "z_mean": np.zeros(d_in, dtype=np.float64),
        "z_scale": np.ones(d_in, dtype=np.float64),
        "centers": np.zeros((1, d_in), dtype=np.float64),
        "ell": 1.0,
        "phi_mean": np.zeros(1, dtype=np.float64),
        "w_nl": np.zeros((1, 3), dtype=np.float64),
        "clip_scale": np.ones(3, dtype=np.float64),
        "lam_nl": math.inf,
    }

def _build_linear_sde(
    A: np.ndarray,
    B: np.ndarray,
    G: np.ndarray,
    intercept: np.ndarray,
    Q: np.ndarray,
    input_dim: int,
) -> Any:
    diff_none = {
        "lam_diff": math.inf,
        "phi_mean": np.zeros(1, dtype=np.float64),
        "phi_scale": np.ones(1, dtype=np.float64),
        "w_diff": np.zeros(1, dtype=np.float64),
        "log_bound": math.log(2.0),
        "log_norm_shift": 0.0,
        "state_dim": 3,
    }
    sde, _ = h6_c4.build_macro_controlled_sde(
        A_lin=A,
        B_lin=B,
        G_lin=G,
        b_lin=intercept,
        rbf_model=_disabled_rbf_model(input_dim),
        diff_model=diff_none,
        Q_1step=Q,
        dt=1.0,
        kappa=1.0,
    )
    return sde



def _fit_linear_branch(
    state_arr: np.ndarray,
    drivers: np.ndarray,
    origins: np.ndarray,
    weights: np.ndarray,
    H_step: int,
    eta: float,
) -> dict[str, Any]:
    inp = np.column_stack((state_arr[origins], state_arr[origins - int(H_step)], drivers))
    target = state_arr[origins + int(H_step)]
    mdl = h6_core.b1_core.fit_conditional_gmm(inp, target, weights, components=1, eta=float(eta))
    A, B, G, b, Q, rho = h6_c11b._extract_k1_generic_affine_step(mdl, 3, int(H_step), 1.0)
    sde = _build_linear_sde(A, B, G, b, Q, inp.shape[1])
    return {"sde": sde, "eta": float(eta), "A": A, "B": B, "G": G, "b": b, "Q": Q, "spectral_radius": float(rho)}


def _roll_branch(
    branch: Mapping[str, Any],
    state_key: str,
    state: Mapping[str, Any],
    rec: Mapping[str, Any],
    origins: np.ndarray,
    H_step: int,
    steps: int,
) -> np.ndarray:
    pred_state = h6_c11b.rollout_macro_sde_det_step(
        sde=branch["sde"],
        state_all=state[state_key],
        u_nom=np.asarray(rec["u_nom"], dtype=np.float64),
        origins=origins,
        first_frame=float(rec["first_frame"]),
        half_period=float(rec["half_period"]),
        H_step=int(H_step),
        steps=int(steps),
        eval_dim=3,
    )
    if state_key == "x":
        return pred_state
    return pred_state + h6_c11b.predict_coupled_huber_paths_step(
        o0=state["o"][origins],
        s0=state["s"][origins],
        s_traj=pred_state,
        thr=state["huber"]["thr"],
        alpha=float(state["huber"]["alpha"]),
        steps=int(steps),
        H_step=int(H_step),
    )


def _roll_pair(
    raw_model: Mapping[str, Any],
    hub_model: Mapping[str, Any],
    state: Mapping[str, Any],
    rec: Mapping[str, Any],
    origins: np.ndarray,
    H_step: int,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    raw = _roll_branch(raw_model, "x", state, rec, origins, H_step, steps)
    hub = _roll_branch(hub_model, "s", state, rec, origins, H_step, steps)
    return raw, hub


def _w46_target(x: np.ndarray, origins: np.ndarray, H_step: int) -> np.ndarray:
    return np.concatenate([x[origins + j * int(H_step)] for j in (4, 5, 6)], axis=1)


def _select_branch_eta(
    *,
    branch_name: str,
    state_arr: np.ndarray,
    state_key: str,
    state: Mapping[str, Any],
    rec: Mapping[str, Any],
    fit_rng: Sequence[int],
    val_rng: Sequence[int],
    H_step: int,
    cycle_frames: int,
    min_origin: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    edges = np.asarray(rec["edges"], dtype=np.int64)
    fit_origins, _, fit_weights = h6_c2.enumerate_guarded_origins(
        edges, fit_rng, future_offset=2 * int(H_step), min_origin=int(min_origin)
    )
    drivers = h6_c11b.driver_features_step(
        np.asarray(rec["u_nom"], dtype=np.float64),
        fit_origins,
        int(H_step),
        float(rec["first_frame"]),
        float(rec["half_period"]),
    )
    val_origins, val_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, val_rng, future_offset=6 * int(H_step), min_origin=int(min_origin)
    )
    target = _w46_target(state["x"], val_origins, H_step)
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    candidate_scores: list[dict[str, float]] = []
    best_key: tuple[float, int] | None = None
    best_model: dict[str, Any] | None = None
    for idx, eta in enumerate(h6_core.b1_core.ETA_GRID):
        candidate = _fit_linear_branch(state_arr, drivers, fit_origins, fit_weights, H_step, float(eta))
        pred = _roll_branch(candidate, state_key, state, rec, val_origins, H_step, 6)
        mse = float(h6_c4._cycle_equal_mse(target, pred[:, s0:s1], val_cids, val_rng))
        candidate_scores.append({"eta": float(eta), "inner_val_w46_mse": mse})
        key = (mse, int(idx))
        if best_key is None or key < best_key:
            best_key, best_model = key, candidate
        del candidate, pred
    if best_model is None:
        raise h6_core.H6Failure(f"no {branch_name} VAR2 candidate fitted", "model_fit_failure")
    return best_model, {
        "selected_eta": float(best_model["eta"]),
        "selected_inner_val_w46_mse": float(best_key[0]),
        "candidate_scores": candidate_scores,
    }


def _select_alpha(
    pred_raw: np.ndarray,
    pred_hub: np.ndarray,
    x: np.ndarray,
    origins: np.ndarray,
    cids: np.ndarray,
    cycle_range: Sequence[int],
    H_step: int,
) -> tuple[float, float]:
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    target = _w46_target(x, origins, H_step)
    best = (math.inf, float(h6_c6.GATE_ALPHA_GRID[0]))
    for alpha in h6_c6.GATE_ALPHA_GRID:
        blend = (1.0 - float(alpha)) * pred_raw + float(alpha) * pred_hub
        mse = float(h6_c4._cycle_equal_mse(target, blend[:, s0:s1], cids, cycle_range))
        if mse < best[0] - 1e-12:
            best = (mse, float(alpha))
    return float(best[1]), float(best[0])


def _fit_branch_disagreement_scale(
    raw_model: Mapping[str, Any],
    hub_model: Mapping[str, Any],
    state: Mapping[str, Any],
    rec: Mapping[str, Any],
    fit_rng: Sequence[int],
    H_step: int,
    min_origin: int,
    alpha: float,
) -> float:
    edges = np.asarray(rec["edges"], dtype=np.int64)
    fit_origins, _, _ = h6_c2.enumerate_guarded_origins(
        edges, fit_rng, future_offset=6 * int(H_step), min_origin=int(min_origin)
    )
    pred_raw, pred_hub = _roll_pair(raw_model, hub_model, state, rec, fit_origins, H_step, 6)
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    del alpha
    return float(np.mean(np.sum((pred_raw[:, s0:s1] - pred_hub[:, s0:s1]) ** 2, axis=1)))


def _fit_stream_cache(
    *,
    raw_model: Mapping[str, Any],
    hub_model: Mapping[str, Any],
    state: Mapping[str, Any],
    rec: Mapping[str, Any],
    fit_rng: Sequence[int],
    eval_origins: np.ndarray,
    alpha_pre: float,
    d_scale_alpha: float,
    cycle_frames: int,
    H_step: int,
    steps: int,
    pairs: Sequence[tuple[float, float]] | None = None,
) -> tuple[dict[float, dict[str, Any]], dict[tuple[float, float], dict[str, Any]]]:
    h = state["huber"]
    return h6_c14._build_stream_cache(
        sde_raw=raw_model["sde"],
        sde_hub=hub_model["sde"],
        x_all=state["x"],
        s_all=state["s"],
        o_all=state["o"],
        thr_x=h["thr"],
        c_clip_s=3.0 * h["sig_fit"],
        alpha_hub_scalar=float(h["alpha"]),
        alpha_pre=float(alpha_pre),
        u_nom=np.asarray(rec["u_nom"], dtype=np.float64),
        edges=np.asarray(rec["edges"], dtype=np.int64),
        fit_cycles=fit_rng,
        eval_origins=eval_origins,
        first_frame=float(rec["first_frame"]),
        half_period=float(rec["half_period"]),
        cycle_frames=int(cycle_frames),
        Hs=int(H_step),
        steps=int(steps),
        d_scale_alpha=float(d_scale_alpha),
        op_h={},
        h_obs_all=np.empty((0, 3), dtype=np.float64),
        h_filt_all=np.empty((0, 3), dtype=np.float64),
        C_sh_s=np.empty((3, 3), dtype=np.float64),
        C_sh_x=np.empty((3, 3), dtype=np.float64),
        zeta_pre=0.0,
        bias_only=True,
        pairs=pairs,
    )


def _select_inner_policies(
    *,
    rec: Mapping[str, Any],
    in_state: Mapping[str, Any],
    in_raw: Mapping[str, Any],
    in_hub: Mapping[str, Any],
    in_fit: Sequence[int],
    in_cal: Sequence[int],
    in_val: Sequence[int],
    H_step: int,
    cycle_frames: int,
    min_origin: int,
) -> dict[str, Any]:
    edges = np.asarray(rec["edges"], dtype=np.int64)
    cal_origins, cal_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, in_cal, future_offset=6 * int(H_step), min_origin=int(min_origin)
    )
    pred_raw_cal, pred_hub_cal = _roll_pair(in_raw, in_hub, in_state, rec, cal_origins, H_step, 6)
    alpha_in_cal, alpha_in_cal_mse = _select_alpha(
        pred_raw_cal, pred_hub_cal, in_state["x"], cal_origins, cal_cids, in_cal, H_step
    )
    d_scale_alpha_in = _fit_branch_disagreement_scale(
        in_raw, in_hub, in_state, rec, in_fit, H_step, min_origin, alpha_in_cal
    )
    val_origins, val_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, in_val, future_offset=6 * int(H_step), min_origin=int(min_origin)
    )
    val_target = _w46_target(in_state["x"], val_origins, H_step)
    bias3d, biasz = _fit_stream_cache(
        raw_model=in_raw,
        hub_model=in_hub,
        state=in_state,
        rec=rec,
        fit_rng=in_fit,
        eval_origins=val_origins,
        alpha_pre=alpha_in_cal,
        d_scale_alpha=d_scale_alpha_in,
        cycle_frames=cycle_frames,
        H_step=H_step,
        steps=6,
    )
    selection = h6_c13._select_gate_and_ttt_fair(
        alpha_mode="plain_ewma",
        zeta_mode="plain_ewma",
        cache_3d=bias3d,
        cache_z=biasz,
        iv6=val_origins,
        ivc6=val_cids,
        tgt_x_val=val_target,
        in_val_rng=in_val,
        d_scale_alpha_in=d_scale_alpha_in,
        d_scale_zeta_in=0.0,
        alpha_in_cal=alpha_in_cal,
        zeta_pre=0.0,
        cycle_frames=cycle_frames,
        Hs=H_step,
        cal_end_in=int(edges[int(in_cal[1])]),
    )
    return {
        "alpha_in_cal": alpha_in_cal,
        "alpha_in_cal_w46_mse": alpha_in_cal_mse,
        "d_scale_alpha_in": d_scale_alpha_in,
        "gate_cfg": selection["gate_cfg"],
        "bias_cfg": selection["ttt_cfg"],
    }


def _score_and_compare(
    *,
    arms: Mapping[str, Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
    test_cycles: Sequence[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def add_pair(lhs: str, rhs: str, lhs_score: Mapping[str, Any], rhs_score: Mapping[str, Any]) -> None:
        win_stats: dict[str, Any] = {}
        for win in WINDOW_NAMES:
            left, right = lhs_score[win], rhs_score[win]
            per_cycle: dict[str, Any] = {}
            for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
                ckey = str(cycle)
                lrow, rrow = left["per_cycle"][ckey], right["per_cycle"][ckey]
                per_cycle[ckey] = {
                    "origin_count": int(lrow["origin_count"]),
                    "delta_trace_S_E": float(lrow["trace_S_E"] - rrow["trace_S_E"]),
                    "delta_trace_D_mean": float(lrow["trace_D_mean"] - rrow["trace_D_mean"]),
                    "delta_trace_centered": float(lrow["trace_centered"] - rrow["trace_centered"]),
                }
            ls, rs = left["cycle_equal_summary"], right["cycle_equal_summary"]
            delta_se = float(ls["trace_S_E"] - rs["trace_S_E"])
            out[f"{lhs}__minus__{rhs}"][win] = {
                "n_origins": int(sum(v["origin_count"] for v in left["per_cycle"].values())),
                "delta_trace_S_E": delta_se,
                "delta_trace_D_mean": float(ls["trace_D_mean"] - rs["trace_D_mean"]),
                "delta_trace_centered": float(ls["trace_centered"] - rs["trace_centered"]),
                "relative_delta_pct": float(100.0 * delta_se / max(abs(float(rs["trace_S_E"])), 1e-12)),
                "per_cycle": per_cycle,
            }

    for new_name, new_score in arms.items():
        for ref_name, ref_score in references.items():
            out[f"{new_name}__minus__{ref_name}"] = {}
            add_pair(new_name, ref_name, new_score, ref_score)
    for lhs, rhs in (
        ("Linear_Huber", "Linear_Raw"),
        ("Linear_PlainEWMA", "Linear_FrozenBlend"),
        ("Linear_PlainBias", "Linear_PlainEWMA"),
    ):
        out[f"{lhs}__minus__{rhs}"] = {}
        add_pair(lhs, rhs, arms[lhs], arms[rhs])
    return out


def _validate_stage_reference(
    old_task: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    H_step: int,
    origins: np.ndarray,
    per_cycle: Mapping[str, int],
    channels_kept: int,
) -> dict[str, Any]:
    expected_cycles = [int(v) for v in fold_spec["final"]["test_cycles"]]
    if int(old_task["H_step"]) != int(H_step):
        raise h6_core.H6Failure("saved comparison H_step mismatch", "reference_mismatch")
    if [int(v) for v in old_task["test_cycles"]] != expected_cycles:
        raise h6_core.H6Failure("saved comparison test_cycles mismatch", "reference_mismatch")
    if int(old_task["test_origin_count"]) != int(origins.size):
        raise h6_core.H6Failure("saved comparison test origin count mismatch", "support_mismatch")
    if int(old_task["channels_kept"]) != int(channels_kept):
        raise h6_core.H6Failure("saved comparison channels_kept mismatch", "reference_mismatch")
    reference_arms = {
        "Ord0": "C15_PlainEWMA_NoAdapt",
        "OrdBias": "C15_PlainEWMA_Bias",
        "OrdTTT": "C15_PlainEWMA_TTT",
    }
    for name in reference_arms.values():
        if name not in old_task["arms"]:
            raise h6_core.H6Failure(f"saved comparison arm missing: {name}", "reference_mismatch")
        for win in WINDOW_NAMES:
            old_per = old_task["arms"][name][win]["per_cycle"]
            if {str(k): int(v) for k, v in per_cycle.items()} != {str(k): int(v["origin_count"]) for k, v in old_per.items()}:
                raise h6_core.H6Failure(f"saved comparison support mismatch in {name}/{win}", "support_mismatch")
    return {
        "comparison_arms": reference_arms,
        "old_test_origin_count": int(old_task["test_origin_count"]),
        "old_channels_kept": int(old_task["channels_kept"]),
    }





def _validate_toy_reference(
    c13_task: Mapping[str, Any],
    c14_task: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    H_step: int,
    origins: np.ndarray,
    per_cycle: Mapping[str, int],
) -> dict[str, Any]:
    test_cycles = [int(v) for v in fold_spec["final"]["test_cycles"]]
    if int(c13_task["H_step"]) != int(H_step) or [int(v) for v in c13_task["test_cycles"]] != test_cycles:
        raise h6_core.H6Failure("saved Toy C13 H/test_cycles mismatch", "reference_mismatch")
    if int(c13_task["n_test_origins"]) != int(origins.size):
        raise h6_core.H6Failure("saved Toy C13 test origin count mismatch", "support_mismatch")
    base_arms = c13_task["track_b_arms"]
    c14_arms = c14_task["arms"]
    max_ttt_diff = 0.0
    for win in WINDOW_NAMES:
        for arm_name, arm in (
            ("C13B_PlainEWMA_NoTTT", base_arms["C13B_PlainEWMA_NoTTT"]),
            ("C13B_PlainEWMA_TTT", base_arms["C13B_PlainEWMA_TTT"]),
        ):
            old_per = arm[win]["per_cycle"]
            if {str(k): int(v) for k, v in per_cycle.items()} != {str(k): int(v["origin_count"]) for k, v in old_per.items()}:
                raise h6_core.H6Failure(f"saved Toy C13 support mismatch in {arm_name}/{win}", "support_mismatch")
        for name, arm in (("C14_PlainEWMA_NoAdapt", c14_arms["C14_PlainEWMA_NoAdapt"]),
                          ("C14_PlainEWMA_Bias_TrackB", c14_arms["C14_PlainEWMA_Bias_TrackB"]),
                          ("C14_PlainEWMA_FastWeightTTT", c14_arms["C14_PlainEWMA_FastWeightTTT"])):
            old_per = arm[win]["per_cycle"]
            if {str(k): int(v) for k, v in per_cycle.items()} != {str(k): int(v["origin_count"]) for k, v in old_per.items()}:
                raise h6_core.H6Failure(f"saved Toy C14 support mismatch in {name}/{win}", "support_mismatch")
        c13_se = float(base_arms["C13B_PlainEWMA_TTT"][win]["cycle_equal_summary"]["trace_S_E"])
        c14_se = float(c14_arms["C14_PlainEWMA_FastWeightTTT"][win]["cycle_equal_summary"]["trace_S_E"])
        max_ttt_diff = max(max_ttt_diff, abs(c13_se - c14_se))
    if max_ttt_diff != 0.0:
        raise h6_core.H6Failure(f"saved Toy C13/C14 PlainTTT anchor differs by {max_ttt_diff}", "reference_mismatch")
    return {
        "comparison_arms": {"Ord0": "C13B_PlainEWMA_NoTTT", "OrdBias": "C14_PlainEWMA_Bias_TrackB", "OrdTTT": "C13B_PlainEWMA_TTT"},
        "c14_plain_ttt_anchor": "C14_PlainEWMA_FastWeightTTT",
        "max_abs_c13_c14_ttt_delta_se": max_ttt_diff,
        "saved_test_origin_count": int(c13_task["n_test_origins"]),
    }


def _coefficient_summary(branch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "eta": float(branch["eta"]),
        "A_current": np.asarray(branch["A"], dtype=np.float64).tolist(),
        "B_lag": np.asarray(branch["B"], dtype=np.float64).tolist(),
        "G_driver": np.asarray(branch["G"], dtype=np.float64).tolist(),
        "intercept": np.asarray(branch["b"], dtype=np.float64).tolist(),
        "companion_spectral_radius": float(branch["spectral_radius"]),
    }


def _evaluate_record_fold(
    *,
    rec: Mapping[str, Any],
    fold: int,
    fold_spec: Mapping[str, Any],
    cohort: str,
    reference_kind: str,
    stage_task: Mapping[str, Any] | None = None,
    c13_task: Mapping[str, Any] | None = None,
    c14_task: Mapping[str, Any] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    Hs = int(rec.get("H_step", h6_c11b.physical_step_frames(float(rec["rate_hz"]))))
    cycle_frames = int(rec.get("cycle_frames", h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))))
    min_origin = cycle_frames + Hs
    edges = np.asarray(rec["edges"], dtype=np.int64)
    y = np.asarray(rec["y"], dtype=np.float64)
    u_nom = np.asarray(rec["u_nom"], dtype=np.float64)
    in_fit = list(fold_spec["inner"]["fit_cycles"])
    in_cal = list(fold_spec["inner"]["calibration_cycles"])
    in_val = list(fold_spec["inner"]["validation_cycles"])
    fin_fit = list(fold_spec["final"]["fit_cycles"])
    fin_cal = list(fold_spec["final"]["calibration_cycles"])
    test_cycles = list(fold_spec["final"]["test_cycles"])

    in_state = _fit_chart_and_huber(rec, in_fit, cycle_frames)
    in_raw, eta_raw_sel = _select_branch_eta(
        branch_name="raw", state_arr=in_state["x"], state_key="x", state=in_state, rec=rec,
        fit_rng=in_fit, val_rng=in_val, H_step=Hs, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    in_hub, eta_hub_sel = _select_branch_eta(
        branch_name="Huber", state_arr=in_state["s"], state_key="s", state=in_state, rec=rec,
        fit_rng=in_fit, val_rng=in_val, H_step=Hs, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    inner_sel = _select_inner_policies(
        rec=rec, in_state=in_state, in_raw=in_raw, in_hub=in_hub, in_fit=in_fit, in_cal=in_cal, in_val=in_val,
        H_step=Hs, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    del in_state

    fin_state = _fit_chart_and_huber(rec, fin_fit, cycle_frames)
    fin_driv_orig, _, fin_w = h6_c2.enumerate_guarded_origins(
        edges, fin_fit, future_offset=2 * Hs, min_origin=min_origin
    )
    fin_drivers = h6_c11b.driver_features_step(u_nom, fin_driv_orig, Hs, float(rec["first_frame"]), float(rec["half_period"]))
    fin_raw = _fit_linear_branch(fin_state["x"], fin_drivers, fin_driv_orig, fin_w, Hs, float(eta_raw_sel["selected_eta"]))
    fin_hub = _fit_linear_branch(fin_state["s"], fin_drivers, fin_driv_orig, fin_w, Hs, float(eta_hub_sel["selected_eta"]))

    cal_origins, cal_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, fin_cal, future_offset=6 * Hs, min_origin=min_origin
    )
    raw_cal, hub_cal = _roll_pair(fin_raw, fin_hub, fin_state, rec, cal_origins, Hs, 6)
    alpha_final, alpha_final_mse = _select_alpha(
        raw_cal, hub_cal, fin_state["x"], cal_origins, cal_cids, fin_cal, Hs
    )
    d_scale_alpha_final = _fit_branch_disagreement_scale(
        fin_raw, fin_hub, fin_state, rec, fin_fit, Hs, min_origin, alpha_final
    )
    test_origins, test_cids, test_per_cycle = h6_c11b.enumerate_common_8h_origins_step(edges, test_cycles, Hs)
    if test_origins.size == 0:
        raise h6_core.H6Failure("empty common test origin set", "support_failure")

    gate_cfg = inner_sel["gate_cfg"]
    bias_cfg = inner_sel["bias_cfg"]
    bias_eta = float(bias_cfg["eta_s"])
    bias_kappa = float(bias_cfg["kappa_beta"])
    pair_set = sorted({(0.0, 0.0), (bias_eta, 0.0)})
    fin_bias3d, fin_biasz = _fit_stream_cache(
        raw_model=fin_raw,
        hub_model=fin_hub,
        state=fin_state,
        rec=rec,
        fit_rng=fin_fit,
        eval_origins=test_origins,
        alpha_pre=alpha_final,
        d_scale_alpha=d_scale_alpha_final,
        cycle_frames=cycle_frames,
        H_step=Hs,
        steps=STRESS_STEPS,
        pairs=pair_set,
    )
    no_bias = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma",
        zeta_mode="plain_ewma",
        res_3d=fin_bias3d[0.0],
        res_z=fin_biasz[(0.0, 0.0)],
        eval_origins=test_origins,
        d_scale_alpha=d_scale_alpha_final,
        d_scale_zeta=0.0,
        alpha_pre=alpha_final,
        zeta_pre=0.0,
        cycle_frames=cycle_frames,
        H_step=Hs,
        kappa_prior=float(gate_cfg["kappa_prior"]),
        gamma_surp_alpha=0.0,
        kappa_zeta=float(h6_c12.KAPPA_ZETA_GRID_C12[-1]),
    )
    with_bias = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma",
        zeta_mode="plain_ewma",
        res_3d=fin_bias3d[bias_eta],
        res_z=fin_biasz[(bias_eta, 0.0)],
        eval_origins=test_origins,
        d_scale_alpha=d_scale_alpha_final,
        d_scale_zeta=0.0,
        alpha_pre=alpha_final,
        zeta_pre=0.0,
        cycle_frames=cycle_frames,
        H_step=Hs,
        kappa_prior=float(gate_cfg["kappa_prior"]),
        gamma_surp_alpha=0.0,
        kappa_zeta=float(h6_c12.KAPPA_ZETA_GRID_C12[-1]),
    )
    bias_gate = h6_c13.apply_common_causal_beta_gate_step(
        dual_noW=no_bias,
        dual_withW=with_bias,
        stream_origins=fin_bias3d[0.0]["stream_context"]["stream_origins"],
        eval_origins=test_origins,
        cycle_frames=cycle_frames,
        H_step=Hs,
        kappa_beta=bias_kappa,
        d_scale_beta_floor=0.05,
    )
    raw_test = fin_bias3d[0.0]["pred_raw"]
    hub_test = fin_bias3d[0.0]["pred_hub"]
    frozen_test = (1.0 - alpha_final) * raw_test + alpha_final * hub_test
    target_test = np.concatenate([fin_state["x"][test_origins + (j + 1) * Hs] for j in range(STRESS_STEPS)], axis=1)
    score_inputs = {
        "Linear_Raw": raw_test,
        "Linear_Huber": hub_test,
        "Linear_FrozenBlend": frozen_test,
        "Linear_PlainEWMA": no_bias["pred_blend"],
        "Linear_PlainBias": bias_gate["pred_blend"],
    }
    arms = {
        name: h6_c8.score_deterministic_windows(pred_24=pred, tgt_24=target_test, cids=test_cids, cycle_range=test_cycles)
        for name, pred in score_inputs.items()
    }
    for name, score in arms.items():
        for win in WINDOW_NAMES:
            observed = {str(k): int(v["origin_count"]) for k, v in score[win]["per_cycle"].items()}
            if observed != {str(k): int(v) for k, v in test_per_cycle.items()}:
                raise h6_core.H6Failure(f"C17 {name}/{win} support differs from common origins", "support_mismatch")

    if reference_kind == "stageiii":
        if stage_task is None:
            raise ValueError("missing StageIII saved task")
        validated = _validate_stage_reference(
            stage_task, fold_spec, Hs, test_origins, test_per_cycle, int(rec["channels"])
        )
        references = {
            "Ord0": stage_task["arms"]["C15_PlainEWMA_NoAdapt"],
            "OrdBias": stage_task["arms"]["C15_PlainEWMA_Bias"],
            "OrdTTT": stage_task["arms"]["C15_PlainEWMA_TTT"],
        }
    else:
        if c13_task is None or c14_task is None:
            raise ValueError("missing Toyoshima saved C13/C14 task")
        validated = _validate_toy_reference(c13_task, c14_task, fold_spec, Hs, test_origins, test_per_cycle)
        references = {
            "Ord0": c13_task["track_b_arms"]["C13B_PlainEWMA_NoTTT"],
            "OrdBias": c14_task["arms"]["C14_PlainEWMA_Bias_TrackB"],
            "OrdTTT": c13_task["track_b_arms"]["C13B_PlainEWMA_TTT"],
        }
    comparisons = _score_and_compare(arms=arms, references=references, test_cycles=test_cycles)
    stream = fin_bias3d[bias_eta]["stream_context"]["stream_origins"]
    ws = fin_bias3d[bias_eta]["Ws_eval"]
    ws_norm = np.linalg.norm(np.asarray(ws, dtype=np.float64), axis=(1, 2)) if ws is not None else np.zeros(test_origins.size)
    alpha_values = np.asarray(no_bias["alpha_3d_eval"], dtype=np.float64)
    beta_values = np.asarray(bias_gate["beta_ttt_u"], dtype=np.float64)
    support_sha = hashlib.sha256(np.ascontiguousarray(test_origins, dtype=np.int64).tobytes()).hexdigest()
    task = {
        "status": "ok",
        "record_id": str(rec["record_id"]),
        "fold": int(fold),
        "cohort": str(cohort),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": Hs,
        "cycle_frames": cycle_frames,
        "n_blocks_total": int(rec["n_cycles"]),
        "channels": int(rec["channels"]),
        "test_cycles": [int(v) for v in test_cycles],
        "n_test_origins": int(test_origins.size),
        "test_origin_sha256": support_sha,
        "test_origin_count_by_cycle": {str(k): int(v) for k, v in test_per_cycle.items()},
        "reference_support_check": validated,
        "selection": {
            "eta_raw": eta_raw_sel,
            "eta_huber_reconstructed_x": eta_hub_sel,
            "alpha_final": alpha_final,
            "alpha_final_cal_w46_mse": alpha_final_mse,
            "kappa_prior_plain_ewma": float(gate_cfg["kappa_prior"]),
            "plain_ewma_inner_val_w46_mse": float(gate_cfg["val_mse"]),
            "bias_eta_s": bias_eta,
            "bias_eta_h": 0.0,
            "kappa_beta": bias_kappa,
            "bias_inner_val_w46_mse": float(bias_cfg["val_mse"]),
            "alpha_inner_cal": float(inner_sel["alpha_in_cal"]),
            "alpha_inner_cal_w46_mse": float(inner_sel["alpha_in_cal_w46_mse"]),
            "d_scale_alpha_final": d_scale_alpha_final,
        },
        "linear_coefficients": {
            "raw": _coefficient_summary(fin_raw),
            "huber_s": _coefficient_summary(fin_hub),
        },
        "huber_decomposition": {
            "slow_update_alpha": float(fin_state["huber"]["alpha"]),
            "clip_threshold": np.asarray(fin_state["huber"]["thr"], dtype=np.float64).tolist(),
        },
        "online_stats": {
            "plain_ewma_alpha_mean": float(np.mean(alpha_values)),
            "plain_ewma_alpha_min": float(np.min(alpha_values)) if alpha_values.size else 0.0,
            "plain_ewma_alpha_max": float(np.max(alpha_values)) if alpha_values.size else 0.0,
            "causal_bias_beta_mean": float(np.mean(beta_values)),
            "causal_bias_beta_max": float(np.max(beta_values)) if beta_values.size else 0.0,
            "causal_bias_beta_active_count": int(np.count_nonzero(beta_values > 0.0)),
            "bias_weight_norm_mean": float(np.mean(ws_norm)) if ws_norm.size else 0.0,
            "bias_weight_norm_max": float(np.max(ws_norm)) if ws_norm.size else 0.0,
            "bias_stream_origin_count": int(stream.size),
        },
        "arms": arms,
        "paired_contrasts": comparisons,
    }
    if extra_meta:
        task.update(dict(extra_meta))
    del in_raw, in_hub, fin_raw, fin_hub, fin_bias3d, fin_biasz, no_bias, with_bias, bias_gate, fin_state
    gc.collect()
    return task


def _reference_for_stage_group(group_id: str, config: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    source = Path(config["source"])
    payload = h6_core.strict_json_load(source)
    tasks, record_ids = _source_task_index(payload)
    return {"payload": payload, "tasks": tasks, "record_ids": record_ids, "source_sha256": h6_core.sha256_file(source), "source_path": str(source.name)}, group_id


def _toy_references() -> dict[str, Any]:
    c13 = h6_core.strict_json_load(TOY_C13_SOURCE)
    c14 = h6_core.strict_json_load(TOY_C14_SOURCE)
    c13_tasks: dict[str, Any] = {}
    c14_tasks: dict[str, Any] = {}
    for cohort_name in ("cohort_awake_anesthesia0", "cohort_anesthesia1"):
        c13_tasks.update(c13[cohort_name]["tasks"])
        c14_tasks.update(c14[cohort_name]["tasks"])
    if set(c13_tasks) != set(c14_tasks):
        raise h6_core.H6Failure("saved C13/C14 external task IDs differ", "reference_mismatch")
    record_ids = _sort_ids([str(task["record_id"]) for task in c13_tasks.values()])
    return {
        "c13": c13,
        "c14": c14,
        "c13_tasks": c13_tasks,
        "c14_tasks": c14_tasks,
        "record_ids": record_ids,
        "c13_source_sha256": h6_core.sha256_file(TOY_C13_SOURCE),
        "c14_source_sha256": h6_core.sha256_file(TOY_C14_SOURCE),
    }


def _task_sort_key(task: Mapping[str, Any]) -> tuple[int, str, int]:
    rid = str(task["record_id"])
    return (int(rid) if rid.isdigit() else 999999, rid, int(task["fold"]))


def _paired_unit_stats(deltas: Sequence[float], rels: Sequence[float], supports: Sequence[int]) -> dict[str, Any]:
    if not deltas:
        return {"n_units": 0, "mean_paired_origin_count": 0.0}
    arr = np.asarray(deltas, dtype=np.float64)
    rel = np.asarray(rels, dtype=np.float64)
    n_support = np.asarray(supports, dtype=np.float64)
    return {
        "n_units": int(arr.size),
        "wins": int(np.count_nonzero(arr < 0.0)),
        "ties": int(np.count_nonzero(arr == 0.0)),
        "losses": int(np.count_nonzero(arr > 0.0)),
        "mean_delta_trace_S_E": float(np.mean(arr)),
        "median_delta_trace_S_E": float(np.median(arr)),
        "p90_delta_trace_S_E": float(np.quantile(arr, 0.90)),
        "worst_delta_trace_S_E": float(np.max(arr)),
        "best_delta_trace_S_E": float(np.min(arr)),
        "mean_relative_delta_pct": float(np.mean(rel)),
        "median_relative_delta_pct": float(np.median(rel)),
        "mean_paired_origin_count": float(np.mean(n_support)),
        "min_paired_origin_count": int(np.min(n_support)),
        "max_paired_origin_count": int(np.max(n_support)),
    }


def _summarize_group(tasks: Mapping[str, Any], *, unit_key: str) -> dict[str, Any]:
    valid = {key: val for key, val in tasks.items() if val.get("status") == "ok"}
    unit_ids = _sort_ids([str(task.get(unit_key, task["record_id"])) for task in valid.values()])
    per_unit: dict[str, Any] = {}
    split_predicates = (
        ("fold_2", lambda t: int(t["fold"]) == 2),
        ("fold_1", lambda t: int(t["fold"]) == 1),
    )
    for uid in unit_ids:
        selected = [(key, t) for key, t in valid.items() if str(t.get(unit_key, t["record_id"])) == uid]
        row: dict[str, Any] = {unit_key: uid, "task_keys": [k for k, _ in sorted(selected, key=lambda item: _task_sort_key(item[1]))]}
        for split, predicate in split_predicates:
            picks = [t for _, t in selected if predicate(t)]
            if not picks:
                row[split] = None
                continue
            split_row: dict[str, Any] = {"n_record_fold_tasks": len(picks)}
            for arm in NEW_ARM_NAMES:
                for win in WINDOW_NAMES:
                    for metric in ("trace_S_E", "trace_D_mean", "trace_centered"):
                        split_row[f"{arm}__{win}__{metric}"] = float(np.mean([
                            t["arms"][arm][win]["cycle_equal_summary"][metric] for t in picks
                        ]))
            comparison_names = sorted({name for t in picks for name in t["paired_contrasts"]})
            for comparison in comparison_names:
                for win in WINDOW_NAMES:
                    vals = [t["paired_contrasts"][comparison][win] for t in picks]
                    for metric in ("delta_trace_S_E", "relative_delta_pct", "delta_trace_D_mean", "delta_trace_centered"):
                        split_row[f"{comparison}__{win}__{metric}"] = float(np.mean([v[metric] for v in vals]))
            split_row["n_test_origins_mean"] = float(np.mean([t["n_test_origins"] for t in picks]))
            row[split] = split_row
        per_unit[uid] = row

    aggregate: dict[str, Any] = {"n_units": len(per_unit), "primary_split": "fold_2"}
    for split, predicate in split_predicates:
        unit_rows = [r[split] for r in per_unit.values() if r[split] is not None]
        if not unit_rows:
            continue
        sec: dict[str, Any] = {"n_units": len(unit_rows), "new_arm_mean": {}, "new_arm_median": {}, "paired_contrasts": {}}
        for arm in NEW_ARM_NAMES:
            for win in WINDOW_NAMES:
                key = f"{arm}__{win}__trace_S_E"
                vals = [float(r[key]) for r in unit_rows]
                sec["new_arm_mean"][f"{arm}__{win}"] = float(np.mean(vals))
                sec["new_arm_median"][f"{arm}__{win}"] = float(np.median(vals))
        comparison_names = sorted({name for t in valid.values() for name in t["paired_contrasts"]})
        for comparison in comparison_names:
            for win in WINDOW_NAMES:
                delta_key = f"{comparison}__{win}__delta_trace_S_E"
                rel_key = f"{comparison}__{win}__relative_delta_pct"
                if delta_key not in unit_rows[0] or rel_key not in unit_rows[0]:
                    continue
                support_by_unit = []
                for uid in per_unit:
                    if per_unit[uid][split] is None:
                        continue
                    unit_tasks = [
                        t for t in valid.values()
                        if str(t.get(unit_key, t["record_id"])) == uid and predicate(t)
                    ]
                    support_by_unit.append(int(np.mean([
                        t["paired_contrasts"][comparison][win]["n_origins"] for t in unit_tasks
                    ])))
                sec["paired_contrasts"][f"{comparison}__{win}"] = _paired_unit_stats(
                    [float(r[delta_key]) for r in unit_rows],
                    [float(r[rel_key]) for r in unit_rows],
                    support_by_unit,
                )
        sec["n_test_origins_unit_mean"] = float(np.mean([r["n_test_origins_mean"] for r in unit_rows]))
        aggregate[split] = sec
    return {"per_unit": per_unit, "aggregate": aggregate}




def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _stage_group(group_id: str, config: Mapping[str, Any]) -> dict[str, Any]:
    source = Path(config["source"])
    if not source.is_file():
        raise h6_core.H6Failure(f"missing saved reference artifact: {source.name}", "missing_reference_artifact")
    source_payload = h6_core.strict_json_load(source)
    source_tasks, record_ids = _source_task_index(source_payload)
    tasks_out: dict[str, Any] = {}
    ref_by_id_fold = source_tasks
    entries = h6_c15.list_hf_origin_candidates(str(config["origin"])) if config["loader"] == "hf" else None
    if entries is not None:
        available = {str(e["sample_id"]) for e in entries}
        missing = [rid for rid in record_ids if rid not in available]
        if missing:
            raise h6_core.H6Failure(f"saved HF IDs missing from manifest: {len(missing)}", "missing_manifest_record")
    for idx, rid in enumerate(record_ids, 1):
        print(f"[C17 {group_id} {idx}/{len(record_ids)}] record={rid}", flush=True)
        try:
            rec = _load_stage_record(group_id, rid, config)
        except Exception as exc:
            reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
            print(f"   load failed ({type(exc).__name__}): {reason}", flush=True)
            for fold in h6_c15.OUTER_FOLDS_C15:
                key = f"{rid}_fold_{fold}"
                tasks_out[key] = {"status": "failed", "record_id": rid, "fold": int(fold), "failure_class": type(exc).__name__, "failure_reason": reason}
            continue
        for fold in h6_c15.OUTER_FOLDS_C15:
            key = f"{rid}_fold_{fold}"
            try:
                fold_spec = h6_c15.build_fold_spec(fold, int(rec["n_cycles"]))
                extra = {"unit_id": rid}
                task = _evaluate_record_fold(
                    rec=rec,
                    fold=fold,
                    fold_spec=fold_spec,
                    cohort=str(config["cohort"]),
                    reference_kind="stageiii",
                    stage_task=ref_by_id_fold[key],
                    extra_meta=extra,
                )
                tasks_out[key] = task
                print(f"   fold={fold} n={task['n_test_origins']} W46={task['arms']['Linear_PlainBias']['W_46']['cycle_equal_summary']['trace_S_E']:.5f}", flush=True)
            except Exception as exc:
                reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
                print(f"   fold={fold} failed ({type(exc).__name__}): {reason}", flush=True)
                tasks_out[key] = {"status": "failed", "record_id": rid, "fold": int(fold), "unit_id": rid, "failure_class": type(exc).__name__, "failure_reason": reason}
        del rec
        gc.collect()
    summary = _summarize_group(tasks_out, unit_key="unit_id")
    completed = sum(1 for task in tasks_out.values() if task.get("status") == "ok")
    expected = len(record_ids) * len(h6_c15.OUTER_FOLDS_C15)
    payload = {
        "schema": "omp.toyoshima.rollout_h6_c17_group_results.v1",
        "status": "complete" if completed == expected else "partial",
        "group": group_id,
        "cohort": str(config["cohort"]),
        "protocol_lock": frozen_protocol_descriptor(),
        "source_reference": {
            "path": source.name,
            "sha256": h6_core.sha256_file(source),
            "schema": str(source_payload.get("schema", "unknown")),
        },
        "membership": {"n_records_expected": len(record_ids), "record_ids": record_ids},
        "task_coverage": {"expected": expected, "completed": completed, "failed_or_partial": expected - completed},
        "elapsed_s": None,
        "summary": summary,
        "tasks": tasks_out,
    }
    payload["output_path"] = f"c17_linear_slow_fast_{group_id}.json"
    return payload


def _toy_group() -> dict[str, Any]:
    refs = _toy_references()
    b1_proto_path = h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json"
    b1_proto = h6_core.strict_json_load(b1_proto_path)
    manifest_rows = h6_late.load_manifest_records()
    record_ids = refs["record_ids"]
    expected_ids = _sort_ids(list(h6_c11b.BLIND_AWAKE_RECORDS) + list(h6_c11b.BLIND_ANESTHESIA_RECORDS))
    if record_ids != expected_ids:
        raise h6_core.H6Failure("saved Toy membership differs from C11b exposed set", "reference_mismatch")
    tasks_out: dict[str, Any] = {}
    for idx, rid in enumerate(record_ids, 1):
        try:
            rec, extra = _load_toy_record(rid, manifest_rows, b1_proto)
        except Exception as exc:
            reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
            print(f"[C17 {TOY_GROUP_KEY} {idx}/{len(record_ids)}] record={rid} load failed ({type(exc).__name__}): {reason}", flush=True)
            for fold in h6_late.OUTER_FOLDS:
                key = f"{rid}_fold_{fold}"
                tasks_out[key] = {"status": "failed", "record_id": rid, "fold": int(fold), "animal_id": "unknown", "anesthesia": -1, "failure_class": type(exc).__name__, "failure_reason": reason}
            continue
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[C17 {TOY_GROUP_KEY} {idx}/{len(record_ids)}] record={rid} fold={fold} animal={extra['animal_id']} anesthesia={extra['anesthesia']}", flush=True)
            try:
                fold_spec = _toy_fold_spec(b1_proto, fold, int(rec["n_cycles"]))
                task = _evaluate_record_fold(
                    rec=rec,
                    fold=fold,
                    fold_spec=fold_spec,
                    cohort="Toyoshima",
                    reference_kind="toy",
                    c13_task=refs["c13_tasks"][key],
                    c14_task=refs["c14_tasks"][key],
                    extra_meta={**extra, "unit_id": extra["animal_id"]},
                )
                tasks_out[key] = task
                print(f"   n={task['n_test_origins']} W46={task['arms']['Linear_PlainBias']['W_46']['cycle_equal_summary']['trace_S_E']:.5f}", flush=True)
            except Exception as exc:
                reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
                print(f"   fold={fold} failed ({type(exc).__name__}): {reason}", flush=True)
                tasks_out[key] = {"status": "failed", "record_id": rid, "fold": int(fold), "animal_id": extra["animal_id"], "anesthesia": extra["anesthesia"], "unit_id": extra["animal_id"], "failure_class": type(exc).__name__, "failure_reason": reason}
        del rec
        gc.collect()
    summary_awake = _summarize_group({k: v for k, v in tasks_out.items() if v.get("anesthesia") == 0}, unit_key="unit_id")
    summary_anesthesia = _summarize_group({k: v for k, v in tasks_out.items() if v.get("anesthesia") == 1}, unit_key="unit_id")
    completed = sum(1 for task in tasks_out.values() if task.get("status") == "ok")
    expected = len(record_ids) * len(h6_late.OUTER_FOLDS)
    payload = {
        "schema": "omp.toyoshima.rollout_h6_c17_group_results.v1",
        "status": "complete" if completed == expected else "partial",
        "group": TOY_GROUP_KEY,
        "cohort": "Toyoshima_exposed_external",
        "protocol_lock": frozen_protocol_descriptor(),
        "source_references": {
            "c13": {"path": TOY_C13_SOURCE.name, "sha256": refs["c13_source_sha256"], "schema": refs["c13"].get("schema")},
            "c14": {"path": TOY_C14_SOURCE.name, "sha256": refs["c14_source_sha256"], "schema": refs["c14"].get("schema")},
            "b1_model_protocol": {"path": b1_proto_path.name, "sha256": h6_core.sha256_file(b1_proto_path)},
            "c14_plain_ttt_global_anchor_max_diff_se": float(refs["c14"].get("max_c14_vs_c13_plain_ttt_diff_SE", math.nan)),
        },
        "membership": {
            "n_records_expected": len(record_ids),
            "record_ids": record_ids,
            "awake_record_count": len(h6_c11b.BLIND_AWAKE_RECORDS),
            "awake_animal_count": 6,
            "anesthesia_record_count": len(h6_c11b.BLIND_ANESTHESIA_RECORDS),
            "anesthesia_animal_count": 8,
            "blindness_claim": False,
        },
        "task_coverage": {"expected": expected, "completed": completed, "failed_or_partial": expected - completed},
        "summary_by_anesthesia": {"awake_anesthesia_0": summary_awake, "anesthesia_1": summary_anesthesia},
        "tasks": tasks_out,
    }
    payload["output_path"] = f"c17_linear_slow_fast_{TOY_GROUP_KEY}.json"
    return payload


def _run_smoke(group_id: str) -> dict[str, Any]:
    if group_id == TOY_GROUP_KEY:
        refs = _toy_references()
        b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
        rid = refs["record_ids"][0]
        rec, extra = _load_toy_record(rid, h6_late.load_manifest_records(), b1_proto)
        fold = 1
        fold_spec = _toy_fold_spec(b1_proto, fold, int(rec["n_cycles"]))
        task = _evaluate_record_fold(rec=rec, fold=fold, fold_spec=fold_spec, cohort="Toyoshima", reference_kind="toy",
                                     c13_task=refs["c13_tasks"][f"{rid}_fold_{fold}"], c14_task=refs["c14_tasks"][f"{rid}_fold_{fold}"], extra_meta=extra)
    else:
        config = STAGEIII_GROUPS[group_id]
        source = h6_core.strict_json_load(config["source"])
        old_tasks, ids = _source_task_index(source)
        rid = ids[0]
        rec = _load_stage_record(group_id, rid, config)
        fold = 1
        fold_spec = h6_c15.build_fold_spec(fold, int(rec["n_cycles"]))
        task = _evaluate_record_fold(rec=rec, fold=fold, fold_spec=fold_spec, cohort=str(config["cohort"]),
                                     reference_kind="stageiii", stage_task=old_tasks[f"{rid}_fold_{fold}"])
    return {
        "smoke": "passed",
        "group": group_id,
        "record_id": rid,
        "fold": fold,
        "n_test_origins": task["n_test_origins"],
        "test_cycles": task["test_cycles"],
        "selected": task["selection"],
        "arm_w46_trace_se": {name: task["arms"][name]["W_46"]["cycle_equal_summary"]["trace_S_E"] for name in NEW_ARM_NAMES},
    }


def run_all(group_ids: Sequence[str], out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = frozen_protocol_descriptor()
    index: dict[str, Any] = {
        "schema": "omp.toyoshima.rollout_h6_c17_index.v1",
        "status": "running",
        "protocol_lock": lock,
        "groups": {},
    }
    _write_json(DEFAULT_INDEX if out_dir == DEFAULT_OUT_DIR else out_dir / DEFAULT_INDEX.name, index)
    for group_id in group_ids:
        start = time.perf_counter()
        try:
            if group_id == TOY_GROUP_KEY:
                payload = _toy_group()
            else:
                payload = _stage_group(group_id, STAGEIII_GROUPS[group_id])
            payload["elapsed_s"] = float(time.perf_counter() - start)
            result_path = out_dir / f"c17_linear_slow_fast_{group_id}.json"
            _write_json(result_path, payload)
            index["groups"][group_id] = {
                "status": payload["status"],
                "output_path": result_path.name,
                "sha256": h6_core.sha256_file(result_path),
                "expected_tasks": int(payload["task_coverage"]["expected"]),
                "completed_tasks": int(payload["task_coverage"]["completed"]),
            }
        except Exception as exc:
            reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
            index["groups"][group_id] = {"status": "blocked", "failure_class": type(exc).__name__, "failure_reason": reason}
            print(f"[C17 {group_id}] group blocked ({type(exc).__name__}): {reason}", flush=True)
        index["status"] = "complete" if len(index["groups"]) == len(group_ids) and all(v["status"] == "complete" for v in index["groups"].values()) else "partial"
        _write_json(DEFAULT_INDEX if out_dir == DEFAULT_OUT_DIR else out_dir / DEFAULT_INDEX.name, index)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="C17 symmetric linear raw/Huber slow-fast baseline evaluation")
    parser.add_argument("--group", choices=tuple(STAGEIII_GROUPS) + (TOY_GROUP_KEY, "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--smoke", action="store_true", help="run one saved record/fold without writing an artifact")
    args = parser.parse_args()
    if args.smoke:
        group_id = "kaplan2020" if args.group == "all" else args.group
        result = _run_smoke(group_id)
        print(json.dumps(h6_core.json_safe(result), sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)
        return
    group_ids = list(STAGEIII_GROUPS) + [TOY_GROUP_KEY] if args.group == "all" else [args.group]
    index = run_all(group_ids, args.out_dir)
    print(json.dumps(h6_core.json_safe(index), sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
