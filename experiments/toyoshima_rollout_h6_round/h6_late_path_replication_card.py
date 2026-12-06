"""Late-Path Procedure Replication Card (H6-LATE-PATH-REPLICATION): W_{4:6} primary & W_{6:8} stress."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_damped_debias_card as h6_damp
import h6_direct_6h_card as h6_dir
import h6_error_decomposition as h6_dec
import h6_slow_subspace_card as h6_slow
import h6_tonic_slow_baseline_card as h6_ton

DATA_ROOT = (h6_core.ROOT / "../data_ladder/c_elegans_salt").resolve()
MODELS_DIR = ROUND_DIR / "late_path_models"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "late_path_replication_results.json"

REPLICATION_RECORDS = ("2", "5", "7")
REFERENCE_RECORDS = ("4", "6")
ALL_RECORDS = REPLICATION_RECORDS + REFERENCE_RECORDS
OUTER_FOLDS = (1, 2)
STRESS_STEPS = 8
STRESS_FUTURE_FRAMES = STRESS_STEPS * h6_core.H  # 232

WINDOWS = {
    "W_46": (9, 18),   # steps 4, 5, 6 (~20-30s) -> 9D primary target
    "W_16": (0, 18),   # steps 1..6 (~5-30s)  -> 18D diagnostic
    "W_13": (0, 9),    # steps 1, 2, 3 (~5-15s) -> 9D diagnostic
    "W_68": (15, 24),  # steps 6, 7, 8 (~30-40s)-> 9D stress test
}
DIRECT_W46_HEADS = ("Arm4_fullY_lagY_Ridge", "Arm4_fullY_lagXZ_Ridge", "Arm4_matched_xz_Ridge")
TEMPERATURE_GRID = tuple(10.0 ** (-1.0 + 0.025 * j) for j in range(81))


def load_manifest_records() -> dict[str, dict[str, str]]:
    manifest_path = DATA_ROOT / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return {str(row["sample_id"]): dict(row) for row in csv.DictReader(handle)}


def load_verified_record(record_id: str, manifest_row: Mapping[str, str], b1_proto: Mapping[str, Any]) -> dict[str, Any]:
    sig_path = DATA_ROOT / "calcium" / f"{record_id}.npy"
    stm_path = DATA_ROOT / "stimulus" / f"{record_id}.npy"
    if not sig_path.is_file() or not stm_path.is_file():
        raise h6_core.H6Failure(f"missing source files for record {record_id}", "missing_source")

    raw_sig = np.load(sig_path, allow_pickle=False)
    raw_stm = np.load(stm_path, allow_pickle=False)
    y = np.asarray(raw_sig.T, dtype=np.float64)
    u_nom = np.asarray(raw_stm[0], dtype=np.float64)
    if y.ndim != 2 or u_nom.ndim != 1 or y.shape[0] != u_nom.shape[0]:
        raise h6_core.H6Failure(f"invalid array shapes for record {record_id}", "invalid_shape")
    if not np.isfinite(y).all() or not np.isfinite(u_nom).all():
        raise h6_core.H6Failure(f"nonfinite values in record {record_id}", "nonfinite_data")

    ff = float(manifest_row["stimulus_first_frame"])
    hp = float(manifest_row["stimulus_period_frames"])
    n_frames = int(y.shape[0])
    n_cycles = int(math.floor((float(n_frames) - ff) / (2.0 * hp)))
    edges = np.asarray([math.floor(ff + k * 2.0 * hp) for k in range(n_cycles + 1)], dtype=np.int64)
    if str(record_id) in b1_proto["records"]:
        expected_edges = np.asarray(b1_proto["records"][str(record_id)]["cycle_edges_frame"], dtype=np.int64)
        if not np.array_equal(edges, expected_edges):
            raise h6_core.H6Failure(f"cycle edges mismatch B1 protocol for record {record_id}", "edge_mismatch")

    return {
        "record_id": str(record_id),
        "sample_name": str(manifest_row["sample_name"]),
        "channels": int(y.shape[1]),
        "frames": n_frames,
        "rate_hz": float(manifest_row["rate_hz"]),
        "first_frame": ff,
        "half_period": hp,
        "n_cycles": n_cycles,
        "edges": edges,
        "y": y,
        "u_nom": u_nom,
        "signal_sha256": h6_core.sha256_file(sig_path),
        "stimulus_sha256": h6_core.sha256_file(stm_path),
    }


def enumerate_common_8h_origins(edges: Sequence[int], test_cycles: Sequence[int]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Enumerate origins u in [max(a, 58), b - 232) supporting both W_{4:6} and W_{6:8}."""
    edge_array = np.asarray(edges, dtype=np.int64)
    c_start, c_stop = int(test_cycles[0]), int(test_cycles[1])
    if c_start < 0 or c_stop > edge_array.size - 1 or c_stop <= c_start:
        raise h6_core.H6Failure("invalid test_cycles range for 8h origins", "support_failure")
    a = int(edge_array[c_start])
    b = int(edge_array[c_stop])
    u_start = max(a, 2 * h6_core.H)
    u_stop = b - STRESS_FUTURE_FRAMES
    if u_stop <= u_start:
        raise h6_core.H6Failure("empty 8h common origin set", "support_failure")
    origins = np.arange(u_start, u_stop, dtype=np.int64)
    cycle_ids = np.searchsorted(edge_array, origins, side="right").astype(np.int64) - 1
    if np.any(cycle_ids < c_start) or np.any(cycle_ids >= c_stop):
        raise h6_core.H6Failure("8h origin fell outside test_cycles", "support_failure")
    per_cycle = {str(c): int(np.count_nonzero(cycle_ids == c)) for c in range(c_start, c_stop)}
    return origins, cycle_ids, per_cycle


def build_driver_path6(u_nom: np.ndarray, origins: np.ndarray, first_frame: float, half_period: float) -> np.ndarray:
    """Build aligned 98D drive feature: 3 early step means (j=0..2) + full 87-frame late drive (u+87:u+174) + 8D phase at u."""
    n = int(origins.size)
    early_means = np.empty((n, 3), dtype=np.float64)
    late_raw = np.empty((n, 3 * h6_core.H), dtype=np.float64)
    for i, u_val in enumerate(origins):
        u = int(u_val)
        for j in range(3):
            early_means[i, j] = float(np.mean(u_nom[u + j * h6_core.H : u + (j + 1) * h6_core.H]))
        late_raw[i] = u_nom[u + 3 * h6_core.H : u + 6 * h6_core.H]
    d1 = h6_core.b1_pipeline.driver_features(u_nom, origins, h6_core.H, first_frame, half_period)
    phase_8 = d1[:, h6_core.H :]  # 8D sin/cos harmonics at u
    out = np.column_stack((early_means, late_raw, phase_8))
    if out.shape != (n, 98) or not np.isfinite(out).all():
        raise h6_core.H6Failure("invalid 98D D_path6 feature matrix", "nonfinite_data")
    return out


def propagate_var2_k_step_generic(
    A_d: np.ndarray,
    B_d: np.ndarray,
    Q_d: np.ndarray,
    x0_d: np.ndarray,
    xminus_d: np.ndarray,
    step_offsets_d: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate exact `steps`-step mean (steps*d,) and (steps*d, steps*d) covariance for d-D VAR(2)."""
    d = A_d.shape[0]
    F_d = np.block([[A_d, B_d], [np.eye(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)]])
    Q_aug = np.zeros((2 * d, 2 * d), dtype=np.float64)
    Q_aug[:d, :d] = Q_d
    mu_z = np.concatenate((np.asarray(x0_d, dtype=np.float64), np.asarray(xminus_d, dtype=np.float64)))
    sig_z: list[np.ndarray] = [np.zeros((2 * d, 2 * d), dtype=np.float64)]
    mu_steps: list[np.ndarray] = []

    for j in range(steps):
        c_j = np.zeros(2 * d, dtype=np.float64)
        c_j[:d] = step_offsets_d[j]
        mu_z = F_d @ mu_z + c_j
        mu_steps.append(mu_z[:d].copy())
        sig_curr = F_d @ sig_z[-1] @ F_d.T + Q_aug
        sig_curr = (sig_curr + sig_curr.T) * 0.5
        sig_z.append(sig_curr)

    cov_full = np.zeros((steps * d, steps * d), dtype=np.float64)
    for k in range(1, steps + 1):
        sl_k = slice(d * (k - 1), d * k)
        cov_zk_zk = sig_z[k]
        cov_full[sl_k, sl_k] = cov_zk_zk[:d, :d]
        cross_z = cov_zk_zk.copy()
        for j in range(k + 1, steps + 1):
            cross_z = F_d @ cross_z
            sl_j = slice(d * (j - 1), d * j)
            block_jk = cross_z[:d, :d]
            cov_full[sl_j, sl_k] = block_jk
            cov_full[sl_k, sl_j] = block_jk.T
    cov_full = (cov_full + cov_full.T) * 0.5
    return np.concatenate(mu_steps), cov_full


def extract_var2_affine_kernels(
    A_d: np.ndarray,
    B_d: np.ndarray,
    G_d: np.ndarray,
    b_d: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Explicit static affine matrices (K_x, K_z, K_D, c) reproducing exact 3*steps x-marginal mean."""
    d = A_d.shape[0]
    ds = d - 3
    m0: list[np.ndarray] = []
    mm: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    h_blocks: list[list[np.ndarray]] = []

    for j in range(steps):
        if j == 0:
            m0_j = A_d.copy()
            mm_j = B_d.copy()
            c_j = b_d.copy()
            h_row = [np.eye(d, dtype=np.float64)]
        elif j == 1:
            m0_j = A_d @ m0[0] + B_d
            mm_j = A_d @ mm[0]
            c_j = b_d + A_d @ c_list[0]
            h_row = [A_d @ h_blocks[0][0], np.eye(d, dtype=np.float64)]
        else:
            m0_j = A_d @ m0[j - 1] + B_d @ m0[j - 2]
            mm_j = A_d @ mm[j - 1] + B_d @ mm[j - 2]
            c_j = b_d + A_d @ c_list[j - 1] + B_d @ c_list[j - 2]
            h_row = []
            for m in range(j + 1):
                if m < j - 1:
                    h_row.append(A_d @ h_blocks[j - 1][m] + B_d @ h_blocks[j - 2][m])
                elif m == j - 1:
                    h_row.append(A_d @ h_blocks[j - 1][m])
                else:
                    h_row.append(np.eye(d, dtype=np.float64))
        m0.append(m0_j)
        mm.append(mm_j)
        c_list.append(c_j)
        h_blocks.append(h_row)

    K_x = np.zeros((3 * steps, 6), dtype=np.float64)
    K_z = np.zeros((3 * steps, 2 * ds), dtype=np.float64)
    K_D = np.zeros((3 * steps, 37 * steps), dtype=np.float64)
    c_aff = np.zeros(3 * steps, dtype=np.float64)
    for j in range(steps):
        r0, r1 = 3 * j, 3 * (j + 1)
        K_x[r0:r1, :3] = m0[j][:3, :3]
        K_x[r0:r1, 3:6] = mm[j][:3, :3]
        if ds > 0:
            K_z[r0:r1, :ds] = m0[j][:3, 3:]
            K_z[r0:r1, ds : 2 * ds] = mm[j][:3, 3:]
        c_aff[r0:r1] = c_list[j][:3]
        for m in range(j + 1):
            K_D[r0:r1, 37 * m : 37 * (m + 1)] = (h_blocks[j][m] @ G_d)[:3, :]
    return K_x, K_z, K_D, c_aff


def fit_rrr_perp_with_state(
    *,
    y_perp: np.ndarray,
    x_all: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    fit_cycles: Sequence[int],
    fit_frame_slice: slice,
    first_frame: float,
    half_period: float,
    lam: float,
    ds: int,
) -> dict[str, Any]:
    """Fit RRR_perp on fit_cycles H6 origins and return readout array + exact projection/scaler state."""
    orig_fit, cids_fit, _ = h6_core.enumerate_h6_origins(edges, fit_cycles)
    if orig_fit.size < 2:
        raise h6_core.H6Failure("insufficient fit H6 origins for RRR_perp", "support_failure")
    w_fit = h6_core.b1_pipeline.cycle_balanced_weights(cids_fit, fit_cycles)
    w_norm = h6_core.b1_core._weights(w_fit, orig_fit.size)

    scaler_perp = h6_core.b1_core.WeightedScaler.fit(y_perp[orig_fit], w_norm, "variance")
    u_fit = scaler_perp.transform(y_perp[orig_fit])

    d6h_fit = h6_dir.build_driver_6h(u_nom, orig_fit, first_frame, half_period)
    c_fit = np.column_stack((x_all[orig_fit], x_all[orig_fit - h6_core.H], d6h_fit))
    target_18_fit = np.concatenate([x_all[orig_fit + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    base_ridge = h6_core.b1_core.fit_gaussian_ridge(c_fit, target_18_fit, w_norm, 10.0)
    r_fit = target_18_fit - base_ridge.predict(c_fit)

    w_rrr, _, _ = h6_slow._weighted_rrr_projection(u_fit, r_fit, w_norm, lam, ds)
    raw_z = scaler_perp.transform(y_perp) @ w_rrr
    z_all, z_mean, z_sd = h6_slow._standardize_by_fit_slice(raw_z, fit_frame_slice)
    return {
        "z_all": z_all,
        "w_rrr": w_rrr,
        "scaler_mean": scaler_perp.mean,
        "scaler_scale": scaler_perp.scale,
        "z_fit_mean": z_mean,
        "z_fit_sd": z_sd,
    }


def _x_idx_steps(d: int, steps: int) -> np.ndarray:
    return np.asarray([j * d + k for j in range(steps) for k in range(3)], dtype=np.int64)


def _evaluate_window_gaussian(
    *,
    targets: np.ndarray,      # (N, dim)
    means: np.ndarray,        # (N, dim)
    cov: np.ndarray,          # (dim, dim)
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
    record_id: str,
    fold: int,
    model_tag: str,
    window_tag: str,
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute separated mean-error vs distributional-calibration metrics + per-origin ES/NLL arrays."""
    n, dim = targets.shape
    c_start, c_stop = int(cycle_range[0]), int(cycle_range[1])
    chol = np.linalg.cholesky(h6_core.b1_core._require_spd(cov, f"{model_tag} {window_tag}"))
    nll = -h6_core.b1_core._logpdf_cholesky(targets, means, chol)

    es = np.empty(n, dtype=np.float64)
    mcse = np.empty(n, dtype=np.float64)
    covg = np.empty((3, n, dim), dtype=np.float64)
    width_90 = np.empty((n, dim), dtype=np.float64)
    q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-LATE", record_id, fold, u, model_tag, f"{window_tag}_A")))
        rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-LATE", record_id, fold, u, model_tag, f"{window_tag}_B")))
        da = means[idx][None, :] + ra.standard_normal((draws_per_block, dim)) @ chol.T
        db = means[idx][None, :] + rb.standard_normal((draws_per_block, dim)) @ chol.T
        es[idx], mcse[idx] = h6_core._energy_score_pairs(da, db, targets[idx])
        pooled = np.concatenate((da, db), axis=0)
        qs = np.quantile(pooled, q_probs, axis=0)
        for lvl_i in range(3):
            low, high = qs[2 * lvl_i], qs[2 * lvl_i + 1]
            covg[lvl_i, idx] = ((targets[idx] >= low) & (targets[idx] <= high)).astype(np.float64)
            if lvl_i == 2:
                width_90[idx] = high - low

    return _summarize_window_arrays(targets - means, nll, es, mcse, covg, width_90, float(np.trace(cov)), cycle_ids, c_start, c_stop)


def _summarize_window_arrays(
    errors: np.ndarray,
    nll: np.ndarray | None,
    es: np.ndarray,
    mcse: np.ndarray,
    covg: np.ndarray,
    width_90: np.ndarray,
    trace_sigma: float | None,
    cycle_ids: np.ndarray,
    c_start: int,
    c_stop: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    per_cycle: dict[str, Any] = {}
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    for cycle in range(c_start, c_stop):
        mask = cycle_ids == cycle
        err_c = errors[mask]
        trace_s_e = float(np.mean(np.sum(err_c * err_c, axis=1)))
        mean_err = np.mean(err_c, axis=0)
        trace_d_mean = float(np.sum(mean_err * mean_err))
        trace_centered = trace_s_e - trace_d_mean
        es_row = h6_core._summarize_cycle_es(es, mcse, mask)
        per_cycle[str(cycle)] = {
            "origin_count": int(np.count_nonzero(mask)),
            "es": es_row,
            "mean_error": {
                "trace_S_E": trace_s_e,
                "trace_D_mean": trace_d_mean,
                "trace_centered": trace_centered,
            },
            "calibration": {
                "nll_mean": None if nll is None else float(np.mean(nll[mask])),
                "trace_Sigma": trace_sigma,
                "trace_excess": None if trace_sigma is None else (trace_s_e - trace_sigma),
                "coverage_50": float(np.mean(covg[0, mask, :])),
                "coverage_80": float(np.mean(covg[1, mask, :])),
                "coverage_90": float(np.mean(covg[2, mask, :])),
                "width_90": float(np.mean(width_90[mask, :])),
            },
        }

    n_cyc = float(len(cycle_keys))
    eq_se = float(np.mean([per_cycle[c]["mean_error"]["trace_S_E"] for c in cycle_keys]))
    eq = {
        "es_mean": float(np.mean([per_cycle[c]["es"]["mean"] for c in cycle_keys])),
        "es_mcse": math.sqrt(sum(per_cycle[c]["es"]["mcse"] ** 2 for c in cycle_keys)) / n_cyc,
        "mean_error": {
            "trace_S_E": eq_se,
            "trace_D_mean": float(np.mean([per_cycle[c]["mean_error"]["trace_D_mean"] for c in cycle_keys])),
            "trace_centered": float(np.mean([per_cycle[c]["mean_error"]["trace_centered"] for c in cycle_keys])),
        },
        "calibration": {
            "nll_mean": None if nll is None else float(np.mean([per_cycle[c]["calibration"]["nll_mean"] for c in cycle_keys])),
            "trace_Sigma": trace_sigma,
            "trace_excess": None if trace_sigma is None else (eq_se - trace_sigma),
            "coverage_50": float(np.mean([per_cycle[c]["calibration"]["coverage_50"] for c in cycle_keys])),
            "coverage_80": float(np.mean([per_cycle[c]["calibration"]["coverage_80"] for c in cycle_keys])),
            "coverage_90": float(np.mean([per_cycle[c]["calibration"]["coverage_90"] for c in cycle_keys])),
            "width_90": float(np.mean([per_cycle[c]["calibration"]["width_90"] for c in cycle_keys])),
        },
    }
    return {"cycle_equal_summary": eq, "per_cycle": per_cycle}, {"es": es, "mcse": mcse, "nll": nll}


def _evaluate_k2_monte_carlo_state_h(
    *,
    model: h6_core.b1_core.ConditionalGMM,
    temperature: float,
    x_all: np.ndarray,
    u_nom: np.ndarray,
    first_frame: float,
    half_period: float,
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
    record_id: str,
    fold: int,
    targets_by_win: Mapping[str, np.ndarray],
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> dict[str, Any]:
    """Forward 8-step K=2 Mixture Gaussian rollout diagnostic using vectorized particle sampling."""
    n = int(origins.size)
    c_start, c_stop = int(cycle_range[0]), int(cycle_range[1])
    q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]
    win_names = ("W_46", "W_16", "W_13", "W_68")
    es_w = {w: np.empty(n, dtype=np.float64) for w in win_names}
    mcse_w = {w: np.empty(n, dtype=np.float64) for w in win_names}
    err_w = {w: np.empty_like(targets_by_win[w]) for w in win_names}
    covg_w = {w: np.empty((3, n, targets_by_win[w].shape[1]), dtype=np.float64) for w in win_names}
    w90_w = {w: np.empty((n, targets_by_win[w].shape[1]), dtype=np.float64) for w in win_names}

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(STRESS_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        draws_pair = []
        for stream in ("A", "B"):
            rng = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-LATE-K2", record_id, fold, u, "state_h_k2_diag", stream)))
            curr = np.repeat(x_all[u][None, :], draws_per_block, axis=0)
            prev = np.repeat(x_all[u - h6_core.H][None, :], draws_per_block, axis=0)
            block = np.empty((draws_per_block, STRESS_STEPS, 3), dtype=np.float64)
            for j in range(STRESS_STEPS):
                drv_rep = np.repeat(drv[j][None, :], draws_per_block, axis=0)
                cond = model.conditional(np.column_stack((curr, prev, drv_rep)), temperature)
                u_rand = rng.random(draws_per_block)
                comp = (u_rand >= cond.weights[:, 0]).astype(np.int64)
                z_norm = rng.standard_normal((draws_per_block, 3))
                lower_chols = np.asarray(cond.lower_cholesky, dtype=np.float64)
                nxt = cond.means[np.arange(draws_per_block), comp] + np.einsum("nij,nj->ni", lower_chols[comp], z_norm)
                block[:, j, :] = nxt
                prev, curr = curr, nxt
            draws_pair.append(block.reshape(draws_per_block, 24))
        da_24, db_24 = draws_pair
        pooled_24 = np.concatenate((da_24, db_24), axis=0)
        for w in win_names:
            s0, s1 = WINDOWS[w]
            tgt = targets_by_win[w][idx]
            da_s, db_s = da_24[:, s0:s1], db_24[:, s0:s1]
            es_w[w][idx], mcse_w[w][idx] = h6_core._energy_score_pairs(da_s, db_s, tgt)
            p_s = pooled_24[:, s0:s1]
            err_w[w][idx] = tgt - np.mean(p_s, axis=0)
            qs = np.quantile(p_s, q_probs, axis=0)
            for lvl_i in range(3):
                low, high = qs[2 * lvl_i], qs[2 * lvl_i + 1]
                covg_w[w][lvl_i, idx] = ((tgt >= low) & (tgt <= high)).astype(np.float64)
                if lvl_i == 2:
                    w90_w[w][idx] = high - low

    out = {}
    for w in win_names:
        res_w, _ = _summarize_window_arrays(err_w[w], None, es_w[w], mcse_w[w], covg_w[w], w90_w[w], None, cycle_ids, c_start, c_stop)
        out[w] = res_w
    return out


def _paired_diff(cand_res: Mapping[str, Any], base_res: Mapping[str, Any], cycle_keys: Sequence[str]) -> dict[str, Any]:
    d_es, d_mc, d_nll, d_se, d_dm = [], [], [], [], []
    per_c = {}
    for c in cycle_keys:
        rc = cand_res["per_cycle"][c]
        rb = base_res["per_cycle"][c]
        de = rc["es"]["mean"] - rb["es"]["mean"]
        dmc = math.sqrt(rc["es"]["mcse"] ** 2 + rb["es"]["mcse"] ** 2)
        dn = rc["calibration"]["nll_mean"] - rb["calibration"]["nll_mean"]
        dse = rc["mean_error"]["trace_S_E"] - rb["mean_error"]["trace_S_E"]
        ddm = rc["mean_error"]["trace_D_mean"] - rb["mean_error"]["trace_D_mean"]
        per_c[c] = {"delta_es": de, "mcse": dmc, "delta_nll": dn, "delta_trace_S_E": dse, "delta_trace_D_mean": ddm}
        d_es.append(de); d_mc.append(dmc); d_nll.append(dn); d_se.append(dse); d_dm.append(ddm)
    n_c = float(len(cycle_keys))
    return {
        "cycle_equal_delta_es_mean": float(np.mean(d_es)),
        "cycle_equal_delta_es_mcse": math.sqrt(sum(m * m for m in d_mc)) / n_c,
        "es_neg_cycles": int(sum(v < 0.0 for v in d_es)),
        "cycle_equal_delta_nll_mean": float(np.mean(d_nll)),
        "nll_neg_cycles": int(sum(v < 0.0 for v in d_nll)),
        "cycle_equal_delta_trace_S_E": float(np.mean(d_se)),
        "se_neg_cycles": int(sum(v < 0.0 for v in d_se)),
        "cycle_equal_delta_trace_D_mean": float(np.mean(d_dm)),
        "valid_cycles": int(n_c),
        "per_cycle": per_c,
    }


def evaluate_record_fold(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    fold_spec_base = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]

    # Adjust fold 2 final test_cycles to [12, rec["n_cycles"]] (16 for records 2,7; 17 for 4,5,6)
    in_fit_rng = list(fold_spec_base["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec_base["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec_base["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec_base["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec_base["final"]["calibration_cycles"])
    fin_tst_rng = [int(fold_spec_base["final"]["test_cycles"][0]), int(rec["n_cycles"])]
    fold_spec = {
        "inner": {"fit_cycles": in_fit_rng, "calibration_cycles": in_cal_rng, "validation_cycles": in_val_rng},
        "final": {"fit_cycles": fin_fit_rng, "calibration_cycles": fin_cal_rng, "test_cycles": fin_tst_rng},
    }

    in_fit_slice = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    fin_fit_slice = slice(int(edges[0]), int(edges[fin_fit_rng[1]]))

    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    x_in = chart_in.transform(y)
    y_perp_in = h6_slow.compute_orthogonal_complement(y, chart_in)

    chart_fin = h6_core.b1_core.PCAChart.fit(y[fin_fit_slice])
    x_fin = chart_fin.transform(y)
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)

    # Common 8h test origins shared by ALL arms & targets
    test_origins, test_cids, test_per_cycle = enumerate_common_8h_origins(edges, fin_tst_rng)
    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]

    target_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(STRESS_STEPS)], axis=1)
    targets_by_win = {w: target_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}

    # -------------------------------------------------------------------------
    # Arm 1: state_h (K=1 VAR(2) anchor + unconstrained K in {1,2} diagnostic)
    # -------------------------------------------------------------------------
    def _build_1step_xy(x_arr: np.ndarray, rng_list: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray, list[slice], np.ndarray]:
        pcs = [h6_core.b1_pipeline.origins_for_cycle_range(edges, cr) for cr in rng_list]
        cnts = [int(p.size) for p in pcs]
        offs = np.cumsum([0] + cnts)
        sls = [slice(int(offs[i]), int(offs[i + 1])) for i in range(len(cnts))]
        orig = np.concatenate(pcs)
        cids = h6_core.b1_pipeline._origin_cycle_ids(orig, edges)
        d1 = h6_core.b1_pipeline.driver_features(u_nom, orig, h6_core.H, first_frame, half_period)
        d2 = h6_core.b1_pipeline.driver_features(u_nom, orig + h6_core.H, h6_core.H, first_frame, half_period)
        inp1 = np.column_stack((x_arr[orig], x_arr[orig - h6_core.H], d1))
        inp2 = np.column_stack((x_arr[orig + h6_core.H], x_arr[orig], d2))
        return orig, cids, sls, {"inp1": inp1, "inp2": inp2, "x1": x_arr[orig + h6_core.H], "x2": x_arr[orig + 2 * h6_core.H]}

    _, in_1s_cids, in_1s_sls, in_1s = _build_1step_xy(x_in, (in_fit_rng, in_cal_rng, in_val_rng))
    w_in_1s = h6_core.b1_pipeline.cycle_balanced_weights(in_1s_cids[in_1s_sls[0]], in_fit_rng)

    # K=1 anchor grid + unconstrained K in {1,2} grid
    best_k1: tuple[tuple[float, int, float], dict[str, Any]] | None = None
    best_uncon: tuple[tuple[float, int, float], dict[str, Any]] | None = None
    for k in (1, 2):
        for eta in h6_core.b1_core.ETA_GRID:
            try:
                m = h6_core.b1_core.fit_conditional_gmm(in_1s["inp1"][in_1s_sls[0]], in_1s["x1"][in_1s_sls[0]], w_in_1s, components=k, eta=float(eta))
                t_in, cal_nll = h6_ton._select_temp_3d(m, in_1s["inp1"][in_1s_sls[1]], in_1s["x1"][in_1s_sls[1]], in_1s_cids[in_1s_sls[1]], in_cal_rng)
                v_nll = h6_core.b1_pipeline._cycle_equal_mean(
                    -m.logpdf(in_1s["inp1"][in_1s_sls[2]], in_1s["x1"][in_1s_sls[2]], t_in)
                    -m.logpdf(in_1s["inp2"][in_1s_sls[2]], in_1s["x2"][in_1s_sls[2]], t_in),
                    in_1s_cids[in_1s_sls[2]],
                    in_val_rng,
                )
                key = (v_nll, k, -float(eta))
                info = {"components": k, "eta": float(eta), "T_inner": t_in, "cal_nll": cal_nll, "val_nll": v_nll}
                if best_uncon is None or key < best_uncon[0]:
                    best_uncon = (key, info)
                if k == 1 and (best_k1 is None or key < best_k1[0]):
                    best_k1 = (key, info)
            except h6_core.b1_core.NumericalFailure:
                continue
    assert best_k1 is not None and best_uncon is not None
    sel_k1, sel_uncon = best_k1[1], best_uncon[1]

    _, fin_1s_cids, fin_1s_sls, fin_1s = _build_1step_xy(x_fin, (fin_fit_rng, fin_cal_rng, fin_tst_rng))
    w_fin_1s = h6_core.b1_pipeline.cycle_balanced_weights(fin_1s_cids[fin_1s_sls[0]], fin_fit_rng)
    state_k1_model = h6_core.b1_core.fit_conditional_gmm(fin_1s["inp1"][fin_1s_sls[0]], fin_1s["x1"][fin_1s_sls[0]], w_fin_1s, components=1, eta=float(sel_k1["eta"]))
    t_state_k1, cal_nll_state_k1 = h6_ton._select_temp_3d(state_k1_model, fin_1s["inp1"][fin_1s_sls[1]], fin_1s["x1"][fin_1s_sls[1]], fin_1s_cids[fin_1s_sls[1]], fin_cal_rng)
    aff_u = h6_core.extract_state_k1_affine(state_k1_model, 1.0)
    aff = h6_core.extract_state_k1_affine(state_k1_model, t_state_k1)

    _, state_cov_18 = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, np.zeros(3), np.zeros(3), np.zeros((6, 3)))
    _, state_cov_24 = propagate_var2_k_step_generic(aff.A, aff.B, aff.Q, np.zeros(3), np.zeros(3), np.zeros((STRESS_STEPS, 3)), STRESS_STEPS)
    chol_state_cov_18 = np.linalg.cholesky(state_cov_18)
    linv_6 = h6_dec.build_impulse_response_matrix(aff.A, aff.B, h6_core.MACRO_STEPS)
    linv_8 = h6_dec.build_impulse_response_matrix(aff.A, aff.B, STRESS_STEPS)

    def _state_h_means_k_steps(orig_arr: np.ndarray, steps: int) -> np.ndarray:
        out = np.empty((orig_arr.size, 3 * steps), dtype=np.float64)
        for i, u_val in enumerate(orig_arr):
            u = int(u_val)
            step_orig = np.asarray([u + j * h6_core.H for j in range(steps)], dtype=np.int64)
            drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
            offs = aff.b[None, :] + drv @ aff.G.T
            mu_k, _ = propagate_var2_k_step_generic(aff.A, aff.B, aff.Q, x_fin[u], x_fin[u - h6_core.H], offs, steps)
            out[i] = mu_k
        return out

    arm1_tst_mean24 = _state_h_means_k_steps(test_origins, STRESS_STEPS)

    arm1_windows: dict[str, Any] = {}
    arm1_arrays: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_w, arr_w = _evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=arm1_tst_mean24[:, s0:s1],
            cov=state_cov_24[s0:s1, s0:s1],
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag="Arm1_state_h",
            window_tag=w,
        )
        arm1_windows[w] = res_w
        arm1_arrays[w] = arr_w

    state_k2_diag: dict[str, Any] | None = None
    if sel_uncon["components"] == 2:
        m_k2 = h6_core.b1_core.fit_conditional_gmm(fin_1s["inp1"][fin_1s_sls[0]], fin_1s["x1"][fin_1s_sls[0]], w_fin_1s, components=2, eta=float(sel_uncon["eta"]))
        t_k2, cal_nll_k2 = h6_ton._select_temp_3d(m_k2, fin_1s["inp1"][fin_1s_sls[1]], fin_1s["x1"][fin_1s_sls[1]], fin_1s_cids[fin_1s_sls[1]], fin_cal_rng)
        k2_win_res = _evaluate_k2_monte_carlo_state_h(
            model=m_k2, temperature=t_k2, x_all=x_fin, u_nom=u_nom, first_frame=first_frame, half_period=half_period,
            origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, record_id=record_id, fold=fold, targets_by_win=targets_by_win,
        )
        state_k2_diag = {"config": {**sel_uncon, "T_final": t_k2, "cal_1step_nll": cal_nll_k2}, "windows": k2_win_res}

    # -------------------------------------------------------------------------
    # Arm 2: state_h + fixed M=29 short-window causal debiasing
    # -------------------------------------------------------------------------
    cal_6h_orig, cal_6h_cids, _ = h6_core.enumerate_h6_origins(edges, fin_cal_rng)
    cal_6h_mean18 = _state_h_means_k_steps(cal_6h_orig, h6_core.MACRO_STEPS)
    cal_6h_tgt18 = np.concatenate([x_fin[cal_6h_orig + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)

    e_past = h6_damp._compute_past_one_step_innovations(x_fin, u_nom, aff, first_frame, half_period)
    cal_b29 = h6_damp.causal_past_innovation_bias_general(x_fin, u_nom, aff, first_frame, half_period, cal_6h_orig, "flat_29", e_past)
    tst_b29 = h6_damp.causal_past_innovation_bias_general(x_fin, u_nom, aff, first_frame, half_period, test_origins, "flat_29", e_past)

    best_m29: tuple[float, float, float, float] | None = None
    for gamma in h6_damp.GAMMA_GRID:
        op6 = h6_damp.damped_shift_operator(linv_6, gamma)
        unit_shift = cal_b29 @ op6.T
        for alpha in h6_damp.ALPHA_GRID:
            nll_c = -h6_core.b1_core._logpdf_cholesky(cal_6h_tgt18, cal_6h_mean18 + float(alpha) * unit_shift, chol_state_cov_18)
            score = h6_core.b1_pipeline._cycle_equal_mean(nll_c, cal_6h_cids, fin_cal_rng)
            cand = (score, float(alpha), -float(gamma), float(gamma))
            if best_m29 is None or cand < best_m29:
                best_m29 = cand
    assert best_m29 is not None
    m29_cal_nll, m29_alpha, _, m29_gamma = best_m29

    g8 = np.asarray([float(m29_gamma) ** j for j in range(STRESS_STEPS)], dtype=np.float64)
    op8 = linv_8 @ np.kron(g8[:, None], np.eye(3, dtype=np.float64))
    arm2_tst_mean24 = arm1_tst_mean24 + float(m29_alpha) * (tst_b29 @ op8.T)

    arm2_windows: dict[str, Any] = {}
    arm2_arrays: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_w, arr_w = _evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=arm2_tst_mean24[:, s0:s1],
            cov=state_cov_24[s0:s1, s0:s1],
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag="Arm2_state_h_M29",
            window_tag=w,
        )
        arm2_windows[w] = res_w
        arm2_arrays[w] = arr_w

    # -------------------------------------------------------------------------
    # Arm 3: RRR-augmented recursive VAR(2) (fixed 1-step x-marginal T_final)
    # -------------------------------------------------------------------------
    best_rrr_key: tuple[float, int, float, float] | None = None
    best_rrr_cfg: dict[str, Any] = {}
    for ds in h6_slow.DS_GRID:
        for lam in h6_slow.RRR_LAMBDA_GRID:
            rrr_in = fit_rrr_perp_with_state(
                y_perp=y_perp_in, x_all=x_in, u_nom=u_nom, edges=edges,
                fit_cycles=in_fit_rng, fit_frame_slice=in_fit_slice, first_frame=first_frame, half_period=half_period,
                lam=lam, ds=ds,
            )
            for eta in h6_core.b1_core.ETA_GRID:
                try:
                    val_nll, temp_in, diag = h6_slow._fit_joint_var2_candidate(
                        x_all_in=x_in, z_all_in=rrr_in["z_all"], u_nom=u_nom, edges=edges,
                        fold_spec=fold_spec, first_frame=first_frame, half_period=half_period, eta=float(eta), d=3 + ds,
                    )
                    cand = (val_nll, ds, -float(eta), float(lam))
                    if best_rrr_key is None or cand < best_rrr_key:
                        best_rrr_key = cand
                        best_rrr_cfg = {"ds": ds, "lambda_sub": float(lam), "eta": float(eta), "T_inner": temp_in, **diag}
                except h6_core.b1_core.NumericalFailure:
                    continue
    if best_rrr_key is None:
        raise h6_core.H6Failure(f"no valid RRR VAR(2) candidate in {record_id}_{fold}", "no_valid_candidate")

    ds_sel = int(best_rrr_cfg["ds"])
    d_sel = 3 + ds_sel
    rrr_fin = fit_rrr_perp_with_state(
        y_perp=y_perp_fin, x_all=x_fin, u_nom=u_nom, edges=edges,
        fit_cycles=fin_fit_rng, fit_frame_slice=fin_fit_slice, first_frame=first_frame, half_period=half_period,
        lam=float(best_rrr_cfg["lambda_sub"]), ds=ds_sel,
    )
    z_fin = rrr_fin["z_all"]
    state_fin = np.column_stack((x_fin, z_fin))

    orig_fit_b1 = h6_core.b1_pipeline.origins_for_cycle_range(edges, fin_fit_rng)
    cids_fit_b1 = h6_core.b1_pipeline._origin_cycle_ids(orig_fit_b1, edges)
    w_fit_b1 = h6_core.b1_pipeline.cycle_balanced_weights(cids_fit_b1, fin_fit_rng)
    drv_fit_b1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit_b1, h6_core.H, first_frame, half_period)
    rrr_gmm = h6_core.b1_core.fit_conditional_gmm(
        np.column_stack((state_fin[orig_fit_b1], state_fin[orig_fit_b1 - h6_core.H], drv_fit_b1)),
        state_fin[orig_fit_b1 + h6_core.H],
        w_fit_b1,
        components=1,
        eta=float(best_rrr_cfg["eta"]),
    )
    A_d_u, B_d_u, G_d_u, b_d_u, Q_d_u, rho_d = h6_slow.extract_k1_generic_affine(rrr_gmm, d_sel, 1.0)

    # Fixed 1-step 3D x-marginal calibration rule
    orig_cal_b1 = h6_core.b1_pipeline.origins_for_cycle_range(edges, fin_cal_rng)
    cids_cal_b1 = h6_core.b1_pipeline._origin_cycle_ids(orig_cal_b1, edges)
    drv_cal_b1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal_b1, h6_core.H, first_frame, half_period)
    mu1_cal_b1 = (b_d_u[None, :] + state_fin[orig_cal_b1] @ A_d_u.T + state_fin[orig_cal_b1 - h6_core.H] @ B_d_u.T + drv_cal_b1 @ G_d_u.T)[:, :3]
    t_rrr_1step, cal_rrr_1step_nll = h6_slow._select_temp_cov(x_fin[orig_cal_b1 + h6_core.H], mu1_cal_b1, Q_d_u[:3, :3], cids_cal_b1, fin_cal_rng, "RRR_VAR2 T1")
    Q_d_scaled = h6_core.b1_core._require_spd(t_rrr_1step * Q_d_u, "RRR_VAR2 scaled Q_d")

    # Extract explicit static affine kernel for 6 steps and 8 steps, and verify exact equivalence
    K_x_8, K_z_8, K_D_8, c_aff_8 = extract_var2_affine_kernels(A_d_u, B_d_u, G_d_u, b_d_u, STRESS_STEPS)
    idx_24 = _x_idx_steps(d_sel, STRESS_STEPS)
    _, rrr_cov_full8 = propagate_var2_k_step_generic(A_d_u, B_d_u, Q_d_scaled, np.zeros(d_sel), np.zeros(d_sel), np.zeros((STRESS_STEPS, d_sel)), STRESS_STEPS)
    rrr_cov_24 = h6_core.b1_core._require_spd(rrr_cov_full8[np.ix_(idx_24, idx_24)], "RRR_VAR2 cov24")

    arm3_tst_mean24 = np.empty((test_origins.size, 24), dtype=np.float64)
    max_affine_diff = 0.0
    for i, u_val in enumerate(test_origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(STRESS_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        off = b_d_u[None, :] + drv @ G_d_u.T
        mu_8d, _ = propagate_var2_k_step_generic(A_d_u, B_d_u, Q_d_scaled, state_fin[u], state_fin[u - h6_core.H], off, STRESS_STEPS)
        mu_x24 = mu_8d[idx_24]
        arm3_tst_mean24[i] = mu_x24
        mu_aff = (
            K_x_8 @ np.concatenate((x_fin[u], x_fin[u - h6_core.H]))
            + K_z_8 @ np.concatenate((z_fin[u], z_fin[u - h6_core.H]))
            + K_D_8 @ drv.reshape(-1)
            + c_aff_8
        )
        max_affine_diff = max(max_affine_diff, float(np.max(np.abs(mu_x24 - mu_aff))))
    if max_affine_diff > 1e-11:
        raise h6_core.H6Failure(f"affine kernel mismatch in {record_id}_{fold}: {max_affine_diff}", "affine_equivalence_error")

    arm3_windows: dict[str, Any] = {}
    arm3_arrays: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_w, arr_w = _evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=arm3_tst_mean24[:, s0:s1],
            cov=rrr_cov_24[s0:s1, s0:s1],
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag="Arm3_rrr_var2",
            window_tag=w,
        )
        arm3_windows[w] = res_w
        arm3_arrays[w] = arr_w

    # -------------------------------------------------------------------------
    # Arm 4: Direct W_{4:6} in R^9 GaussianRidge heads (fullY+lagY, fullY+lagXZ, matched_xz)
    # -------------------------------------------------------------------------
    def _build_direct_stage_w46(x_arr: np.ndarray, z_arr: np.ndarray, ranges: Sequence[Sequence[int]]) -> dict[str, Any]:
        pcs = [h6_core.enumerate_h6_origins(edges, cr) for cr in ranges]
        orig = np.concatenate([p[0] for p in pcs])
        cids = np.concatenate([p[1] for p in pcs])
        cnts = [int(p[0].size) for p in pcs]
        offs = np.cumsum([0] + cnts)
        sls = [slice(int(offs[i]), int(offs[i + 1])) for i in range(len(cnts))]
        dp6 = build_driver_path6(u_nom, orig, first_frame, half_period)
        y_cur, y_prev = y[orig], y[orig - h6_core.H]
        x_cur, x_prev = x_arr[orig], x_arr[orig - h6_core.H]
        z_cur, z_prev = z_arr[orig], z_arr[orig - h6_core.H]
        tgt_w46 = np.concatenate([x_arr[orig + j * h6_core.H] for j in (4, 5, 6)], axis=1)
        return {
            "origins": orig,
            "cycle_ids": cids,
            "slices": sls,
            "ranges": [list(r) for r in ranges],
            "target": tgt_w46,
            "inputs": {
                "Arm4_fullY_lagY_Ridge": np.column_stack((y_cur, y_prev, dp6)),
                "Arm4_fullY_lagXZ_Ridge": np.column_stack((y_cur, x_prev, z_prev, dp6)),
                "Arm4_matched_xz_Ridge": np.column_stack((x_cur, x_prev, z_cur, z_prev, dp6)),
            },
        }

    # Build inner RRR using selected (ds_sel, lambda_sub) cleanly for Arm 4 inner/final stages
    rrr_in_for_arm4 = fit_rrr_perp_with_state(
        y_perp=y_perp_in, x_all=x_in, u_nom=u_nom, edges=edges,
        fit_cycles=in_fit_rng, fit_frame_slice=in_fit_slice, first_frame=first_frame, half_period=half_period,
        lam=float(best_rrr_cfg["lambda_sub"]), ds=ds_sel,
    )
    in_w46_stage = _build_direct_stage_w46(x_in, rrr_in_for_arm4["z_all"], (in_fit_rng, in_cal_rng, in_val_rng))
    fin_w46_stage = _build_direct_stage_w46(x_fin, z_fin, (fin_fit_rng, fin_cal_rng, fin_tst_rng))

    # Build final test feature matrices on exact common 8h test_origins!
    dp6_test = build_driver_path6(u_nom, test_origins, first_frame, half_period)
    arm4_test_inputs = {
        "Arm4_fullY_lagY_Ridge": np.column_stack((y[test_origins], y[test_origins - h6_core.H], dp6_test)),
        "Arm4_fullY_lagXZ_Ridge": np.column_stack((y[test_origins], x_fin[test_origins - h6_core.H], z_fin[test_origins - h6_core.H], dp6_test)),
        "Arm4_matched_xz_Ridge": np.column_stack((x_fin[test_origins], x_fin[test_origins - h6_core.H], z_fin[test_origins], z_fin[test_origins - h6_core.H], dp6_test)),
    }

    in_fit_sl, in_cal_sl, in_val_sl = in_w46_stage["slices"]
    w_in_w46 = h6_core.b1_pipeline.cycle_balanced_weights(in_w46_stage["cycle_ids"][in_fit_sl], in_fit_rng)
    fin_fit_sl, fin_cal_sl, _ = fin_w46_stage["slices"]
    w_fin_w46 = h6_core.b1_pipeline.cycle_balanced_weights(fin_w46_stage["cycle_ids"][fin_fit_sl], fin_fit_rng)

    arm4_results: dict[str, Any] = {}
    arm4_arrays: dict[str, Any] = {}
    arm4_saved_models: dict[str, tuple[h6_core.b1_core.GaussianRidge, float]] = {}

    for hname in DIRECT_W46_HEADS:
        x_in_mat = in_w46_stage["inputs"][hname]
        best_r: tuple[tuple[float, float], dict[str, Any]] | None = None
        for reg in h6_dir.RIDGE_LAMBDA_GRID:
            try:
                m_in = h6_core.b1_core.fit_gaussian_ridge(x_in_mat[in_fit_sl], in_w46_stage["target"][in_fit_sl], w_in_w46, float(reg))
                pred_cal = m_in.predict(x_in_mat[in_cal_sl])
                t_in, cal_nll_in = h6_slow._select_temp_cov(in_w46_stage["target"][in_cal_sl], pred_cal, m_in.covariance, in_w46_stage["cycle_ids"][in_cal_sl], in_cal_rng, f"{hname} inner T")
                val_nll = h6_core.b1_pipeline._cycle_equal_mean(-m_in.logpdf(x_in_mat[in_val_sl], in_w46_stage["target"][in_val_sl], t_in), in_w46_stage["cycle_ids"][in_val_sl], in_val_rng)
                key = (val_nll, -float(reg))
                if best_r is None or key < best_r[0]:
                    best_r = (key, {"lambda": float(reg), "T_inner": t_in, "inner_cal_nll": cal_nll_in, "inner_val_nll": val_nll})
            except h6_core.b1_core.NumericalFailure:
                continue
        if best_r is None:
            raise h6_core.H6Failure(f"no valid Ridge candidate for {hname} in {record_id}_{fold}", "no_valid_candidate")
        sel_r = best_r[1]

        x_fin_mat = fin_w46_stage["inputs"][hname]
        m_fin = h6_core.b1_core.fit_gaussian_ridge(x_fin_mat[fin_fit_sl], fin_w46_stage["target"][fin_fit_sl], w_fin_w46, float(sel_r["lambda"]))
        t_fin, cal_nll_fin = h6_slow._select_temp_cov(fin_w46_stage["target"][fin_cal_sl], m_fin.predict(x_fin_mat[fin_cal_sl]), m_fin.covariance, fin_w46_stage["cycle_ids"][fin_cal_sl], fin_cal_rng, f"{hname} final T")
        boundary = bool(t_fin == TEMPERATURE_GRID[0] or t_fin == TEMPERATURE_GRID[-1])

        tst_pred_9 = m_fin.predict(arm4_test_inputs[hname])
        tst_cov_9 = h6_core.b1_core._require_spd(t_fin * m_fin.covariance, f"{hname} final cov9")
        res_w46, arr_w46 = _evaluate_window_gaussian(
            targets=targets_by_win["W_46"],
            means=tst_pred_9,
            cov=tst_cov_9,
            origins=test_origins,
            cycle_ids=test_cids,
            cycle_range=fin_tst_rng,
            record_id=record_id,
            fold=fold,
            model_tag=hname,
            window_tag="W_46",
        )
        arm4_results[hname] = {
            "config": {**sel_r, "input_dim": int(x_fin_mat.shape[1]), "T_final": t_fin, "final_cal_nll": cal_nll_fin, "temperature_at_boundary": boundary},
            "W_46": res_w46,
        }
        arm4_arrays[hname] = arr_w46
        arm4_saved_models[hname] = (m_fin, t_fin)

    # -------------------------------------------------------------------------
    # Paired Comparisons on Primary Target W_{4:6}, W_{1:6}, and Stress Test W_{6:8}
    # -------------------------------------------------------------------------
    paired = {
        "W_46": {
            "Arm3_rrr_var2__minus__Arm1_state_h": _paired_diff(arm3_windows["W_46"], arm1_windows["W_46"], cycle_keys),
            "Arm3_rrr_var2__minus__Arm2_state_h_M29": _paired_diff(arm3_windows["W_46"], arm2_windows["W_46"], cycle_keys),
            "Arm3_rrr_var2__minus__Arm4_fullY_lagY_Ridge": _paired_diff(arm3_windows["W_46"], arm4_results["Arm4_fullY_lagY_Ridge"]["W_46"], cycle_keys),
            "Arm3_rrr_var2__minus__Arm4_fullY_lagXZ_Ridge": _paired_diff(arm3_windows["W_46"], arm4_results["Arm4_fullY_lagXZ_Ridge"]["W_46"], cycle_keys),
            "Arm3_rrr_var2__minus__Arm4_matched_xz_Ridge": _paired_diff(arm3_windows["W_46"], arm4_results["Arm4_matched_xz_Ridge"]["W_46"], cycle_keys),
            "Arm2_state_h_M29__minus__Arm1_state_h": _paired_diff(arm2_windows["W_46"], arm1_windows["W_46"], cycle_keys),
            "Arm4_fullY_lagY_Ridge__minus__Arm1_state_h": _paired_diff(arm4_results["Arm4_fullY_lagY_Ridge"]["W_46"], arm1_windows["W_46"], cycle_keys),
        },
        "W_16": {
            "Arm3_rrr_var2__minus__Arm1_state_h": _paired_diff(arm3_windows["W_16"], arm1_windows["W_16"], cycle_keys),
            "Arm2_state_h_M29__minus__Arm1_state_h": _paired_diff(arm2_windows["W_16"], arm1_windows["W_16"], cycle_keys),
            "Arm3_rrr_var2__minus__Arm2_state_h_M29": _paired_diff(arm3_windows["W_16"], arm2_windows["W_16"], cycle_keys),
        },
        "W_13": {
            "Arm3_rrr_var2__minus__Arm1_state_h": _paired_diff(arm3_windows["W_13"], arm1_windows["W_13"], cycle_keys),
            "Arm2_state_h_M29__minus__Arm1_state_h": _paired_diff(arm2_windows["W_13"], arm1_windows["W_13"], cycle_keys),
        },
        "W_68": {
            "Arm3_rrr_var2__minus__Arm1_state_h": _paired_diff(arm3_windows["W_68"], arm1_windows["W_68"], cycle_keys),
            "Arm3_rrr_var2__minus__Arm2_state_h_M29": _paired_diff(arm3_windows["W_68"], arm2_windows["W_68"], cycle_keys),
            "Arm2_state_h_M29__minus__Arm1_state_h": _paired_diff(arm2_windows["W_68"], arm1_windows["W_68"], cycle_keys),
        },
    }

    # -------------------------------------------------------------------------
    # Persist full operators, projections, and scalers for replayability
    # -------------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = MODELS_DIR / f"record_{record_id}_fold_{fold}_operators.npz"
    npz_payload: dict[str, Any] = {
        "pca_mean": chart_fin.mean,
        "pca_scale": chart_fin.scale,
        "pca_components": chart_fin.components,
        "pca_eigenvalues": chart_fin.eigenvalues,
        "rrr_scaler_mean": rrr_fin["scaler_mean"],
        "rrr_scaler_scale": rrr_fin["scaler_scale"],
        "rrr_W_proj": rrr_fin["w_rrr"],
        "rrr_z_fit_mean": rrr_fin["z_fit_mean"],
        "rrr_z_fit_sd": rrr_fin["z_fit_sd"],
        "state_h_A": aff_u.A,
        "state_h_B": aff_u.B,
        "state_h_G": aff_u.G,
        "state_h_b": aff_u.b,
        "state_h_Q_unit": aff_u.Q,
        "state_h_T_final": np.asarray([t_state_k1], dtype=np.float64),
        "state_h_Q_scaled": aff.Q,
        "m29_alpha": np.asarray([m29_alpha], dtype=np.float64),
        "m29_gamma": np.asarray([m29_gamma], dtype=np.float64),
        "rrr_var2_A": A_d_u,
        "rrr_var2_B": B_d_u,
        "rrr_var2_G": G_d_u,
        "rrr_var2_b": b_d_u,
        "rrr_var2_Q_unit": Q_d_u,
        "rrr_var2_T_final_1step": np.asarray([t_rrr_1step], dtype=np.float64),
        "rrr_var2_Q_scaled": Q_d_scaled,
        "rrr_var2_K_x": K_x_8,
        "rrr_var2_K_z": K_z_8,
        "rrr_var2_K_D": K_D_8,
        "rrr_var2_c_affine": c_aff_8,
        "common_test_origins": test_origins,
        "common_test_cycle_ids": test_cids,
    }
    prefix_map = {
        "Arm4_fullY_lagY_Ridge": "arm4_fullY_lagY",
        "Arm4_fullY_lagXZ_Ridge": "arm4_fullY_lagXZ",
        "Arm4_matched_xz_Ridge": "arm4_matched_xz",
    }
    for hname, pfx in prefix_map.items():
        mod, tf = arm4_saved_models[hname]
        npz_payload[f"{pfx}_scaler_mean"] = mod.input_scaler.mean
        npz_payload[f"{pfx}_scaler_scale"] = mod.input_scaler.scale
        npz_payload[f"{pfx}_intercept"] = mod.intercept
        npz_payload[f"{pfx}_coefficients"] = mod.coefficients
        npz_payload[f"{pfx}_cov_unit"] = mod.covariance
        npz_payload[f"{pfx}_T_final"] = np.asarray([tf], dtype=np.float64)

    np.savez(npz_path, **npz_payload)
    npz_sha = h6_core.sha256_file(npz_path)

    return {
        "record_id": str(record_id),
        "cohort_role": "exploratory_replication" if str(record_id) in REPLICATION_RECORDS else "reference_baseline",
        "outer_fold": int(fold),
        "channels": int(rec["channels"]),
        "n_complete_cycles": int(rec["n_cycles"]),
        "test_cycles": fin_tst_rng,
        "common_8h_origin_count": int(test_origins.size),
        "common_8h_per_cycle_counts": test_per_cycle,
        "operator_archive": {"path": npz_path.relative_to(h6_core.ROOT).as_posix(), "sha256": npz_sha},
        "arms": {
            "Arm1_state_h": {
                "config": {**sel_k1, "T_final": t_state_k1, "cal_1step_nll": cal_nll_state_k1, "spectral_radius": aff.spectral_radius},
                "unconstrained_k_diag": sel_uncon,
                "state_h_k2_diag": state_k2_diag,
                "windows": arm1_windows,
            },
            "Arm2_state_h_M29": {
                "config": {"mode": "flat_29", "alpha": m29_alpha, "gamma": m29_gamma, "cal_18d_nll": m29_cal_nll},
                "windows": arm2_windows,
            },
            "Arm3_rrr_var2": {
                "config": {**best_rrr_cfg, "state_dim": d_sel, "T_final_1step": t_rrr_1step, "cal_1step_nll": cal_rrr_1step_nll, "spectral_radius_final": rho_d, "max_affine_kernel_diff": max_affine_diff},
                "windows": arm3_windows,
            },
            "Arm4_direct_W46": arm4_results,
        },
        "paired_comparisons": paired,
    }


def run_late_path_replication(output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = load_manifest_records()

    records_meta: dict[str, Any] = {}
    records_loaded: dict[str, dict[str, Any]] = {}
    for rid in ALL_RECORDS:
        rec = load_verified_record(rid, manifest_rows[rid], b1_proto)
        records_loaded[rid] = rec
        records_meta[rid] = {
            "sample_name": rec["sample_name"],
            "cohort_role": "exploratory_replication" if rid in REPLICATION_RECORDS else "reference_baseline",
            "channels": rec["channels"],
            "frames": rec["frames"],
            "rate_hz": rec["rate_hz"],
            "n_complete_cycles": rec["n_cycles"],
            "cycle_edges_frame": rec["edges"].tolist(),
            "signal_sha256": rec["signal_sha256"],
            "stimulus_sha256": rec["stimulus_sha256"],
        }

    tasks: dict[str, Any] = {}
    for rid in ALL_RECORDS:
        for fold in OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-LATE] Running {key}...", flush=True)
            tasks[key] = evaluate_record_fold(rec=records_loaded[rid], b1_proto=b1_proto, fold=fold)

    payload = {
        "schema": "omp.toyoshima.rollout_h6_late_path_replication.v1",
        "status": "ok",
        "primary_target": "W_46 (steps 4..6, ~20-30s) joint 9D Energy Score on common 8h origins",
        "stress_target": "W_68 (steps 6..8, ~30-40s) without refit or temperature re-selection",
        "exploratory_replication_records": list(REPLICATION_RECORDS),
        "reference_records": list(REFERENCE_RECORDS),
        "records_metadata": records_meta,
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_late_path_replication()
    compact = {}
    for k, tv in res["tasks"].items():
        w46_cmp = tv["paired_comparisons"]["W_46"]
        w68_cmp = tv["paired_comparisons"]["W_68"]
        compact[k] = {
            "origins": tv["common_8h_origin_count"],
            "arm1_es46": tv["arms"]["Arm1_state_h"]["windows"]["W_46"]["cycle_equal_summary"]["es_mean"],
            "arm3_cfg": {kk: tv["arms"]["Arm3_rrr_var2"]["config"][kk] for kk in ("ds", "lambda_sub", "eta", "T_final_1step", "spectral_radius_final")},
            "W46_arm3_vs_arm1": {x: w46_cmp["Arm3_rrr_var2__minus__Arm1_state_h"][x] for x in ("cycle_equal_delta_es_mean", "es_neg_cycles", "cycle_equal_delta_nll_mean", "nll_neg_cycles", "valid_cycles")},
            "W46_arm3_vs_arm2_m29": {x: w46_cmp["Arm3_rrr_var2__minus__Arm2_state_h_M29"][x] for x in ("cycle_equal_delta_es_mean", "es_neg_cycles", "cycle_equal_delta_nll_mean")},
            "W46_arm3_vs_fullY_lagY": {x: w46_cmp["Arm3_rrr_var2__minus__Arm4_fullY_lagY_Ridge"][x] for x in ("cycle_equal_delta_es_mean", "es_neg_cycles", "cycle_equal_delta_nll_mean")},
            "W46_arm3_vs_matched_xz": {x: w46_cmp["Arm3_rrr_var2__minus__Arm4_matched_xz_Ridge"][x] for x in ("cycle_equal_delta_es_mean", "es_neg_cycles", "cycle_equal_delta_nll_mean")},
            "W46_arm2_m29_vs_arm1": {x: w46_cmp["Arm2_state_h_M29__minus__Arm1_state_h"][x] for x in ("cycle_equal_delta_es_mean", "es_neg_cycles", "cycle_equal_delta_nll_mean")},
            "W68_arm3_vs_arm1": {x: w68_cmp["Arm3_rrr_var2__minus__Arm1_state_h"][x] for x in ("cycle_equal_delta_es_mean", "es_neg_cycles", "cycle_equal_delta_nll_mean", "nll_neg_cycles")},
        }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
