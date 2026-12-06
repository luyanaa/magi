"""C22 descriptive probabilistic calibration audit for shared-support rollout records."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2, rankdata, spearmanr

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c20_probabilistic_and_event_locked_card as c20

Z_50 = 0.6744897501960817
Z_80 = 1.2815515655446004
Z_90 = 1.6448536269514722
COVERAGE_LEVELS = (50, 80, 90)
ES_DRAWS_PER_BLOCK = 128
ES_CHUNK_SIZE = 256
RISK_LAYERS = {"all", "onset_kept", "quiet", "early", "late"}


def _as_9d(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 9:
        raise ValueError(f"{name} must have shape (n, 9); received {arr.shape}")
    return arr



def _json_float(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _score_points(
    errors: np.ndarray,
    chol_sigma0: np.ndarray,
    scales: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return per-origin Gaussian scores; marginal and joint coverage stay distinct."""
    n = int(errors.shape[0])
    d = 9
    if n == 0:
        return {
            "mse_9d": np.empty(0),
            "mse_per_dim": np.empty(0),
            "nll_9d": np.empty(0),
            "marginal_cov50": np.empty(0),
            "marginal_cov80": np.empty(0),
            "marginal_cov90": np.empty(0),
            "marginal_cov90_by_axis": np.empty((0, d)),
            "joint_cov50_chi2_9d": np.empty(0),
            "joint_cov80_chi2_9d": np.empty(0),
            "joint_cov90_chi2_9d": np.empty(0),
            "width90": np.empty(0),
            "scale_mean": np.empty(0),
        }
    err_sq = np.sum(errors * errors, axis=1)
    z_err = solve_triangular(chol_sigma0, errors.T, lower=True, check_finite=False)
    quad = np.sum(z_err * z_err, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol_sigma0))))
    nll = 0.5 * (d * math.log(2.0 * math.pi) + logdet + d * np.log(scales) + quad / scales)

    diag_sigma0 = np.sum(chol_sigma0 * chol_sigma0, axis=1)
    marginal_sd = np.sqrt(scales[:, None] * diag_sigma0[None, :])
    abs_z = np.abs(errors) / np.maximum(marginal_sd, 1e-12)
    marginal_cov = {
        50: abs_z <= Z_50,
        80: abs_z <= Z_80,
        90: abs_z <= Z_90,
    }
    joint_quad = quad / scales
    joint_cov = {
        level: joint_quad <= float(chi2.ppf(level / 100.0, df=d))
        for level in COVERAGE_LEVELS
    }
    return {
        "mse_9d": err_sq,
        "mse_per_dim": np.mean(errors * errors, axis=1),
        "nll_9d": nll,
        "marginal_cov50": np.mean(marginal_cov[50], axis=1),
        "marginal_cov80": np.mean(marginal_cov[80], axis=1),
        "marginal_cov90": np.mean(marginal_cov[90], axis=1),
        "marginal_cov90_by_axis": marginal_cov[90].astype(np.float64),
        "joint_cov50_chi2_9d": joint_cov[50].astype(np.float64),
        "joint_cov80_chi2_9d": joint_cov[80].astype(np.float64),
        "joint_cov90_chi2_9d": joint_cov[90].astype(np.float64),
        "width90": np.mean(2.0 * Z_90 * marginal_sd, axis=1),
        "scale_mean": scales,
    }


def _summary_for_indices(
    point_values: Mapping[str, np.ndarray],
    indices: np.ndarray,
) -> dict[str, Any]:
    if indices.size == 0:
        return {key: None for key in point_values}
    n = int(indices.size)
    result: dict[str, Any] = {}
    for key, values in point_values.items():
        selected = values[indices]
        if key == "es_mcse":
            result[key] = _json_float(math.sqrt(float(np.sum(selected * selected))) / n)
        elif key == "marginal_cov90_by_axis":
            result[key] = np.mean(selected, axis=0).astype(np.float64).tolist()
        else:
            result[key] = _json_float(np.mean(selected))
    return result


def _layer_score_summary(
    point_values: Mapping[str, np.ndarray],
    cids: np.ndarray,
    selected: np.ndarray,
) -> dict[str, Any]:
    indices = np.flatnonzero(selected)
    unique_blocks = np.unique(cids[indices]) if indices.size else np.empty(0, dtype=np.int64)
    weighted = _summary_for_indices(point_values, indices)
    if indices.size == 0:
        block_equal = {key: None for key in point_values}
    else:
        per_block = [
            _summary_for_indices(point_values, indices[cids[indices] == block])
            for block in unique_blocks
        ]
        block_equal: dict[str, Any] = {}
        for key in point_values:
            vals = [entry[key] for entry in per_block]
            if key == "es_mcse":
                block_equal[key] = _json_float(
                    math.sqrt(sum(float(value) ** 2 for value in vals if value is not None))
                    / len(per_block)
                )
            elif key == "marginal_cov90_by_axis":
                block_equal[key] = np.mean(np.asarray(vals, dtype=np.float64), axis=0).tolist()
            else:
                block_equal[key] = _json_float(np.mean(vals))
    block_weights = {
        str(int(block)): int(np.count_nonzero(cids[indices] == block))
        for block in unique_blocks
    }
    return {
        "n_origins": int(indices.size),
        "n_blocks": int(unique_blocks.size),
        "block_origin_counts": block_weights,
        "block_origin_weighted": weighted,
        "block_equal": block_equal,
    }


def _paired_es_by_arm(
    errors_by_arm: Mapping[str, np.ndarray],
    cholesky_by_arm: Mapping[str, np.ndarray],
    online_scales_by_arm: Mapping[str, np.ndarray],
    seed_key: str,
) -> dict[str, dict[str, np.ndarray]]:
    """Score shared standard-normal draws across arms without storing the full draws."""
    if not errors_by_arm:
        return {}
    n = next(iter(errors_by_arm.values())).shape[0]
    seed_a = c20.h6_core.derive_seed("C20-PROB", seed_key, 2, 0, "es", "A")
    seed_b = c20.h6_core.derive_seed("C20-PROB", seed_key, 2, 0, "es", "B")
    rng_a = np.random.default_rng(seed_a)
    rng_b = np.random.default_rng(seed_b)
    outputs = {
        arm: {
            "Static": np.empty(n, dtype=np.float64),
            "OnlineScale": np.empty(n, dtype=np.float64),
            "Static_mcse": np.empty(n, dtype=np.float64),
            "OnlineScale_mcse": np.empty(n, dtype=np.float64),
        }
        for arm in errors_by_arm
    }
    for start in range(0, n, ES_CHUNK_SIZE):
        end = min(n, start + ES_CHUNK_SIZE)
        bsz = end - start
        za = rng_a.standard_normal((bsz, ES_DRAWS_PER_BLOCK, 9))
        zb = rng_b.standard_normal((bsz, ES_DRAWS_PER_BLOCK, 9))
        for arm, errors in errors_by_arm.items():
            chol = cholesky_by_arm[arm]
            da_base = za @ chol.T
            db_base = zb @ chol.T
            t2_base = 0.5 * np.linalg.norm(da_base - db_base, axis=2)
            for mode, scales in (
                ("Static", np.ones(end - start, dtype=np.float64)),
                ("OnlineScale", online_scales_by_arm[arm][start:end]),
            ):
                sqrt_s = np.sqrt(scales)
                da = da_base * sqrt_s[:, None, None]
                t1 = np.linalg.norm(da - errors[start:end, None, :], axis=2)
                t2 = t2_base * sqrt_s[:, None]
                paired = t1 - t2
                outputs[arm][mode][start:end] = np.mean(paired, axis=1)
                outputs[arm][f"{mode}_mcse"][start:end] = np.std(paired, axis=1, ddof=1) / math.sqrt(ES_DRAWS_PER_BLOCK)
    return outputs


def _rank_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    positive = labels.astype(bool)
    n_pos = int(np.count_nonzero(positive))
    n_neg = int(positive.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    if np.all(scores == scores[0]):
        return 0.5
    ranks = rankdata(scores, method="average")
    return float((np.sum(ranks[positive]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _risk_metrics(signal: np.ndarray, error2: np.ndarray, cal_p90_err2: float | None) -> dict[str, Any]:
    n = int(signal.size)
    rho: float | None = None
    if n >= 2 and np.ptp(signal) > 0.0 and np.ptp(error2) > 0.0:
        rho = _json_float(spearmanr(signal, error2).statistic)
    q20 = _json_float(np.quantile(signal, 0.20)) if n else None
    q80 = _json_float(np.quantile(signal, 0.80)) if n else None
    ratio: float | None = None
    if n and q20 is not None and q80 is not None and q80 > q20:
        high = error2[signal >= q80]
        low = error2[signal <= q20]
        if high.size and low.size:
            low_mean = float(np.mean(low))
            if low_mean > 0.0:
                ratio = _json_float(float(np.mean(high)) / low_mean)
    exceed_auc = None
    if n and cal_p90_err2 is not None:
        exceed_auc = _rank_auc(signal, error2 > cal_p90_err2)
    return {
        "spearman_risk_vs_error2": rho,
        "risk_q20": q20,
        "risk_q80": q80,
        "top_quintile_over_bottom_quintile_error2_ratio": ratio,
        "auroc_error2_exceeds_cal_p90": exceed_auc,
    }


def _latest_matured_error2(
    stream_origins: np.ndarray,
    stream_errors: np.ndarray,
    eval_origins: np.ndarray,
    H_step: int,
) -> np.ndarray:
    result = np.full(eval_origins.size, np.nan, dtype=np.float64)
    if stream_origins.size == 0:
        return result
    matured_at = stream_origins + 6 * int(H_step)
    latest = np.searchsorted(matured_at, eval_origins, side="right") - 1
    usable = latest >= 0
    if np.any(usable):
        result[usable] = np.sum(stream_errors[latest[usable]] ** 2, axis=1)
    return result


def _mask_layer_key(window: str, name: str) -> str:
    for separator in (":", "/", "__", "_"):
        prefix = f"{window}{separator}"
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _masks_for_window(
    masks: Mapping[str, np.ndarray],
    window: str,
    n_origins: int,
    windows: Sequence[str],
) -> dict[str, np.ndarray]:
    selected: dict[str, np.ndarray] = {}
    separators = (":", "/", "__", "_")
    for name, values in masks.items():
        prefixed_window = next(
            (
                candidate
                for candidate in windows
                if any(name.startswith(f"{candidate}{sep}") for sep in separators)
            ),
            None,
        )
        if prefixed_window is not None and prefixed_window != window:
            continue
        arr = np.asarray(values, dtype=bool)
        if arr.ndim != 1 or arr.size != n_origins:
            raise ValueError(f"mask {name!r} must have shape ({n_origins},); received {arr.shape}")
        selected[name] = arr
    return selected


def _risk_report(
    *,
    layers: Mapping[str, np.ndarray],
    errors: np.ndarray,
    online_scale: np.ndarray,
    latest_stream_error2: np.ndarray,
    cal_errors: np.ndarray,
    stim_risk: np.ndarray | None,
    window: str,
) -> dict[str, Any]:
    cal_err2 = np.sum(cal_errors * cal_errors, axis=1)
    cal_p90 = float(np.quantile(cal_err2, 0.90)) if cal_err2.size else None
    error2 = np.sum(errors * errors, axis=1)
    report: dict[str, Any] = {}
    for layer_name, layer_mask in layers.items():
        if _mask_layer_key(window, layer_name) not in RISK_LAYERS:
            continue
        common = layer_mask & np.isfinite(online_scale) & np.isfinite(latest_stream_error2)
        if stim_risk is not None:
            common &= np.isfinite(stim_risk)
        idx = np.flatnonzero(common)
        entry: dict[str, Any] = {
            "n": int(idx.size),
            "n_scale_defined": int(np.count_nonzero(layer_mask & np.isfinite(online_scale))),
            "n_latest_matured_defined": int(np.count_nonzero(layer_mask & np.isfinite(latest_stream_error2))),
            "cal_p90_error2_threshold": _json_float(cal_p90),
            "common_support": "same layer origins with OnlineScale and latest matured 6H residual; known-plan signal also finite when supplied",
            "static_scale_s1": _risk_metrics(np.ones(idx.size, dtype=np.float64), error2[idx], cal_p90),
            "online_scale": _risk_metrics(online_scale[idx], error2[idx], cal_p90),
            "latest_matured_stream_error2": _risk_metrics(latest_stream_error2[idx], error2[idx], cal_p90),
        }
        if stim_risk is not None:
            entry["n_planned_risk_defined"] = int(np.count_nonzero(layer_mask & np.isfinite(stim_risk)))
            entry["known_plan_only"] = {
                **_risk_metrics(stim_risk[idx], error2[idx], cal_p90),
                "planned_active_fraction": _json_float(np.mean(stim_risk[idx] > 0.0)) if idx.size else None,
            }
        report[layer_name] = entry
    return report


def audit_probabilistic_record(
    *,
    origins: np.ndarray,
    cids: np.ndarray,
    H_step: int,
    cycle_frames: int,
    cal_cycles: Sequence[int],
    cal_cids: np.ndarray,
    stream_origins: np.ndarray,
    masks: Mapping[str, np.ndarray],
    windows: Mapping[str, Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    record_id: str,
    stim_risk: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit 9D residual calibration by window, mean arm, and origin mask.

    Each arm supplies (e_fit, e_cal, e_stream, e_test), all target-minus-mean
    residuals. Static and causal OnlineScale scores share that arm's fitted C20
    covariance/temperature. ``onset_kept.archive_origin_weighted`` is the pooled
    origin-weighted estimate; it must not be substituted for block-equal results.
    """
    test_origins = np.asarray(origins, dtype=np.int64)
    test_cids = np.asarray(cids, dtype=np.int64)
    stream_o = np.asarray(stream_origins, dtype=np.int64)
    cal_block_ids = np.asarray(cal_cids, dtype=np.int64)
    if test_origins.ndim != 1 or test_cids.shape != test_origins.shape:
        raise ValueError("origins and cids must be one-dimensional arrays with identical shapes")
    if stream_o.ndim != 1 or cal_block_ids.ndim != 1:
        raise ValueError("stream_origins and cal_cids must be one-dimensional")
    if int(H_step) <= 0 or int(cycle_frames) <= 0:
        raise ValueError("H_step and cycle_frames must be positive")
    if len(cal_cycles) != 2:
        raise ValueError("cal_cycles must be a half-open (start, stop) pair")
    all_masks: dict[str, np.ndarray] = {}
    for name, values in masks.items():
        arr = np.asarray(values, dtype=bool)
        if arr.ndim != 1 or arr.size != test_origins.size:
            raise ValueError(f"mask {name!r} must have shape ({test_origins.size},); received {arr.shape}")
        all_masks[name] = arr
    if "all" not in all_masks:
        all_masks["all"] = np.ones(test_origins.size, dtype=bool)

    summary: dict[str, Any] = {
        "schema": "omp.toyoshima.rollout_h6_c22_calibration.v1",
        "record_id": str(record_id),
        "method": {
            "base_covariance_and_temperature": "h6_c20.fit_base_cov_and_temp, fit-only second moment plus final.cal NLL temperature",
            "online_scale": "h6_c20.compute_causal_online_scale_stream; matured residuals satisfy v + 6*H_step <= u",
            "score_modes": "Static s=1 and OnlineScale use the same arm-specific fitted mean residuals and base covariance",
            "coverage_names": "marginal_cov* averages channelwise intervals; joint_cov*_chi2_9d is Mahalanobis chi-square coverage",
            "inference": "descriptive only; no per-record p-values or confidence claims",
            "nonfinite_residual_policy": "any non-finite value in e_fit/e_cal/e_stream/e_test raises ValueError; no rows are removed",
        },
        "windows": {},
    }

    for window, arm_specs in windows.items():
        window_masks = _masks_for_window(
            all_masks,
            str(window),
            test_origins.size,
            tuple(str(name) for name in windows),
        )
        for arm, arrays in arm_specs.items():
            if len(arrays) != 4:
                raise ValueError(f"{window}/{arm} must provide e_fit, e_cal, e_stream, e_test")
        test_arrays = {
            arm: tuple(_as_9d(f"{window}/{arm}/{name}", values) for name, values in zip(
                ("e_fit", "e_cal", "e_stream", "e_test"), arrays
            ))
            for arm, arrays in arm_specs.items()
        }
        for arm, arrays in test_arrays.items():
            for name, residuals in zip(("e_fit", "e_cal", "e_stream", "e_test"), arrays):
                if not np.all(np.isfinite(residuals)):
                    raise ValueError(f"{window}/{arm}/{name} contains non-finite residuals")
            if arrays[1].shape[0] != cal_block_ids.size:
                raise ValueError(f"{window}/{arm}/e_cal and cal_cids must have identical row counts")
            if arrays[2].shape[0] != stream_o.size:
                raise ValueError(f"{window}/{arm}/e_stream and stream_origins must have identical row counts")
            if arrays[3].shape[0] != test_origins.size:
                raise ValueError(f"{window}/{arm}/e_test and origins must have identical row counts")
        valid_origins = test_origins
        valid_cids = test_cids
        valid_masks = window_masks
        e_test_by_arm = {arm: arrays[3] for arm, arrays in test_arrays.items()}

        calibrated: dict[str, dict[str, Any]] = {}
        online_scales_by_arm: dict[str, np.ndarray] = {}
        cholesky_by_arm: dict[str, np.ndarray] = {}
        usable_errors_by_arm: dict[str, np.ndarray] = {}
        for arm, (e_fit, e_cal, e_stream, _) in test_arrays.items():
            fit_values = e_fit
            cal_values = e_cal
            cal_ids = cal_block_ids
            stream_values = e_stream
            stream_ids = stream_o
            if stream_ids.size > 1 and np.any(np.diff(stream_ids) <= 0):
                raise ValueError(f"{window}/{arm}/stream_origins must be strictly increasing")
            if fit_values.shape[0] == 0:
                calibrated[arm] = {
                    "calibration": {
                        "n_fit": 0,
                        "n_cal": int(cal_values.shape[0]),
                        "temperature": None,
                        "sigma0_9x9": None,
                    },
                    "layers": {},
                    "risk": {},
                }
                continue
            sigma0, temperature, chol = c20.fit_base_cov_and_temp(
                e_fit=fit_values,
                e_cal=cal_values,
                cal_cids=cal_ids,
                cal_cycles=cal_cycles,
            )
            online = c20.compute_causal_online_scale_stream(
                stream_origins=stream_ids,
                e_stream_9d=stream_values,
                chol_sigma0=chol,
                eval_origins=valid_origins,
                cycle_frames=cycle_frames,
                H_step=H_step,
            )
            online_scales_by_arm[arm] = online
            cholesky_by_arm[arm] = chol
            usable_errors_by_arm[arm] = e_test_by_arm[arm]
            calibrated[arm] = {
                "calibration": {
                    "n_fit": int(fit_values.shape[0]),
                    "n_cal": int(cal_values.shape[0]),
                    "temperature": _json_float(temperature),
                    "sigma0_9x9": np.asarray(sigma0, dtype=np.float64).tolist(),
                    "calibration_scope": "arm-specific residual fit; static and OnlineScale share sigma0",
                },
                "layers": {},
                "risk": {},
            }

        scoreable_arms = list(usable_errors_by_arm)
        seed_key = f"C21B:randi_top26:{record_id}:{window}"
        es_by_arm = _paired_es_by_arm(
            {arm: usable_errors_by_arm[arm] for arm in scoreable_arms},
            {arm: cholesky_by_arm[arm] for arm in scoreable_arms},
            {arm: online_scales_by_arm[arm] for arm in scoreable_arms},
            seed_key,
        )
        for arm in scoreable_arms:
            error = usable_errors_by_arm[arm]
            chol = cholesky_by_arm[arm]
            scale = online_scales_by_arm[arm]
            static_points = _score_points(error, chol, np.ones(error.shape[0], dtype=np.float64))
            online_points = _score_points(error, chol, scale)
            static_points["es_9d"] = es_by_arm[arm]["Static"]
            static_points["es_mcse"] = es_by_arm[arm]["Static_mcse"]
            online_points["es_9d"] = es_by_arm[arm]["OnlineScale"]
            online_points["es_mcse"] = es_by_arm[arm]["OnlineScale_mcse"]
            for layer_name, layer_mask in valid_masks.items():
                layer_summary = _layer_score_summary(static_points, valid_cids, layer_mask)
                online_summary = _layer_score_summary(online_points, valid_cids, layer_mask)
                modes = {
                    "Static": {
                        "block_origin_weighted": layer_summary["block_origin_weighted"],
                        "block_equal": layer_summary["block_equal"],
                    },
                    "OnlineScale": {
                        "block_origin_weighted": online_summary["block_origin_weighted"],
                        "block_equal": online_summary["block_equal"],
                    },
                }
                entry: dict[str, Any] = {
                    "n_origins": layer_summary["n_origins"],
                    "n_blocks": layer_summary["n_blocks"],
                    "block_origin_counts": layer_summary["block_origin_counts"],
                    "modes": modes,
                }
                if _mask_layer_key(str(window), layer_name) == "onset_kept":
                    entry["archive_origin_weighted"] = {
                        mode: values["block_origin_weighted"] for mode, values in modes.items()
                    }
                calibrated[arm]["layers"][layer_name] = entry

            if arm == "IsoKnown":
                stream_ids = stream_o
                valid_stream_errors = test_arrays[arm][2]
                if stream_ids.size > 1 and np.any(np.diff(stream_ids) <= 0):
                    raise ValueError(f"{window}/{arm}/stream_origins must be strictly increasing")
                latest_error2 = _latest_matured_error2(stream_ids, valid_stream_errors, test_origins, H_step)
                plan = None
                if stim_risk is not None and window in stim_risk:
                    plan_arr = np.asarray(stim_risk[window], dtype=np.float64)
                    if plan_arr.shape != test_origins.shape:
                        raise ValueError(f"stim_risk[{window!r}] must have shape ({test_origins.size},)")
                    plan = plan_arr
                calibrated[arm]["risk"] = _risk_report(
                    layers=valid_masks,
                    errors=usable_errors_by_arm[arm],
                    online_scale=online_scales_by_arm[arm],
                    latest_stream_error2=latest_error2,
                    cal_errors=test_arrays[arm][1],
                    stim_risk=plan,
                    window=str(window),
                )

        for arm, result in calibrated.items():
            if not result["layers"] and result["calibration"]["n_fit"] == 0:
                for layer_name, layer_mask in valid_masks.items():
                    selected = np.flatnonzero(layer_mask)
                    block_ids = np.unique(valid_cids[selected]) if selected.size else np.empty(0, dtype=np.int64)
                    result["layers"][layer_name] = {
                        "n_origins": int(selected.size),
                        "n_blocks": int(block_ids.size),
                        "block_origin_counts": {
                            str(int(block)): int(np.count_nonzero(valid_cids[selected] == block))
                            for block in block_ids
                        },
                        "modes": {
                            "Static": {"block_origin_weighted": None, "block_equal": None},
                            "OnlineScale": {"block_origin_weighted": None, "block_equal": None},
                        },
                    }
                    if _mask_layer_key(str(window), layer_name) == "onset_kept":
                        result["layers"][layer_name]["archive_origin_weighted"] = {
                            "Static": None,
                            "OnlineScale": None,
                        }

        summary["windows"][str(window)] = {"mean_arms": calibrated}
    return {"summary": summary}
