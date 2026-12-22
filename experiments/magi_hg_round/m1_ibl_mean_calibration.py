"""Paired forward comparison of causal mean tracking against a frozen mean."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
from urllib.error import URLError

import numpy as np

from . import m0_ibl as m0, m0_ibl_sources as src
from . import m1_ibl_regional_baseline as m1, m1_ibl_temporal as temporal
from .m0_ibl_sources import IntakeError

PROTOCOL = m1.ROOT / "results/magi_hg/m1_ibl_mean_calibration_v1_protocol.json"
PROTOCOL_SHA256 = "5fd057af0825eb6cf978fe510a8fc837f569eeb020dcc3e798ba4e6339c7ffd5"
FROZEN = "frozen_mean"
CAUSAL = "causal_mean"


def _new_windows(lock: dict) -> list[list[int]]:
    end = lock["excluded_temporal_windows_s"][-1][1]
    width = lock["pairs"][0]["evaluation_s"][1] - lock["pairs"][0]["evaluation_s"][0]
    windows = []
    for pair in lock["pairs"]:
        a, b = pair["calibration_s"]
        c, d = pair["evaluation_s"]
        if not (end + lock["minimum_gap_s"] <= a < b == c < d and b-a == d-c == width):
            raise IntakeError("Calibration/evaluation intervals overlap or do not preserve the locked lengths/gaps")
        windows.extend(([a, b], [c, d]))
        end = d
    return windows


def _previous_temporal(config: dict, archive: dict) -> dict:
    earlier = temporal._load_pin(config["sources"]["m1_temporal_results"])
    locked = m1._pinned_json(temporal.PROTOCOL, temporal.PROTOCOL_SHA256)
    if (not earlier["acceptance"]["engineering_pass"] or earlier["protocol_sha256"] != temporal.PROTOCOL_SHA256
            or earlier["runner_sha256"] != temporal._sha(Path(temporal.__file__))
            or earlier["m1_results_sha256"] != config["sources"]["m1_results"]["sha256"]
            or earlier["window_lock"] != locked["windows"]
            or earlier["window_lock"]["session_axis_half_open_s"] != config["windows"]["excluded_temporal_windows_s"]
            or any(earlier["identity"][k] != archive["session"][k] for k in ("subject", "eid", "pid", "probe_name"))):
        raise IntakeError("Mean calibration does not bind the exact earlier M1 temporal evidence")
    return earlier


def _verify_temporal_ranges(received: list[dict], earlier: list[dict]) -> None:
    known = {(o["purpose"], o["row_group"]): o for o in earlier if "byte_range_half_open" in o}
    for row in received:
        if "byte_range_half_open" not in row:
            continue
        witness = known.get((row["purpose"], row["row_group"]))
        if witness is not None and any(row[k] != witness[k] for k in ("url", "listed_etag", "byte_range_half_open", "sha256")):
            raise IntakeError("Earlier M1 temporal range identity or digest differs")
        row["matches_prior_temporal_range"] = witness is not None


def _track(calibration: np.ndarray, evaluation: np.ndarray, eta: float) -> tuple[np.ndarray, np.ndarray]:
    b = np.zeros(calibration.shape[1])
    for row in calibration:
        b += eta * (row - b)
    initial = b.copy()
    through_origin = np.empty_like(evaluation)
    for t, row in enumerate(evaluation):
        b += eta * (row - b)
        through_origin[t] = b
    return initial, through_origin


def _means(z_at_origin: np.ndarray, through_origin: np.ndarray, power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frozen = z_at_origin @ power.T
    return frozen, frozen + through_origin - through_origin @ power.T


def _score(error_z: np.ndarray, scale: np.ndarray, factor: np.ndarray, envelope: np.ndarray,
           nll_constant: float) -> dict:
    whitened = np.linalg.solve(factor, error_z.T)
    return {"rmse_hz_per_unit": m1._point_rmse(error_z, scale),
            "signed_mean_bias_hz_per_unit": (error_z.mean(axis=0) * scale).tolist(),
            "joint_nll_nats": float(nll_constant + np.square(whitened).sum() / (2*len(error_z))),
            "marginal_90_coverage": (np.abs(error_z) <= envelope).mean(axis=0).tolist()}


def _forecast(evaluation_z: np.ndarray, offsets: np.ndarray, scale: np.ndarray, kernels: dict,
              first_s: int, groups: dict) -> dict:
    by_arm = {FROZEN: {}, CAUSAL: {}}
    origins, gains = {}, {}
    for name, leads in groups.items():
        n = len(evaluation_z) - max(leads)
        if n < 1:
            raise IntakeError("Locked assessment block has no common forecast origins")
        origins[name] = {"count": n, "leads_s": leads, "first_origin_bin_start_s": first_s, "last_origin_bin_start_s": first_s+n-1}
        for h in leads:
            power, factor, envelope, constant = kernels[h]
            target = evaluation_z[h:h+n]
            preds = _means(evaluation_z[:n], offsets[:n], power)
            for key, pred in zip((FROZEN, CAUSAL), preds):
                by_arm[key][str(h)] = _score(pred - target, scale, factor, envelope, constant)
            gains[str(h)] = by_arm[FROZEN][str(h)]["joint_nll_nats"] - by_arm[CAUSAL][str(h)]["joint_nll_nats"]
    return {"origins": origins, "by_arm": by_arm, "nll_gain_nats": gains}


def _generation_contrast(residuals: np.ndarray, paths_frozen: np.ndarray, mean_fit: np.ndarray, scale: np.ndarray,
                         initial_offset: np.ndarray, observed: np.ndarray, fixed_features: dict, gen_cfg: dict,
                         dt: int, pair_distance: float, base_negative: float) -> dict:
    shifted_mean = mean_fit + initial_offset * scale
    shifted_paths = paths_frozen + initial_offset * scale
    features = m1._features(shifted_paths, gen_cfg, dt)
    invariant = {key: float(np.abs(features[key]-fixed_features[key]).max()) for key in (
        "population_cov_hz2", "acf_lag_by_region", "psd_low_fraction_by_region")}
    obs_mean = observed.mean(axis=0)
    obs_z = (observed-mean_fit)/scale

    def item(offset, expected, negative):
        to_data = np.linalg.norm(residuals - (obs_z-offset), axis=(-2,-1)).mean()
        return {"generating_mean_hz_per_unit": expected.tolist(),
                "abs_mean_error_hz_per_unit": np.abs(expected-obs_mean).tolist(),
                "path_energy_fit_z": float((to_data - pair_distance/2) / math.sqrt(observed.size)),
                "negative_rate_fraction": negative}

    return {"observed_mean_hz_per_unit": obs_mean.tolist(), "within_path_max_abs_delta": invariant,
            FROZEN: item(0.0,mean_fit,base_negative),
            CAUSAL: item(initial_offset,shifted_mean,float((shifted_paths < 0).mean()))}


def _decision(sets: list[dict], forecast: dict, gate: dict) -> dict:
    long = str(forecast["primary_horizon_s"])
    short = str(forecast["short_guard_horizon_s"])
    n = sum(s[long] >= gate["min_30s_joint_nll_gain_nats"] for s in sets)
    short_pass = all(s[short] >= -gate["max_1s_joint_nll_penalty_nats"] for s in sets)
    return {"meets_30s_margin_windows": n, "scored_window_pairs": len(sets),
            "every_1s_guard_passes": short_pass,
            "independent_animal_followup_warranted": n >= gate["required_30s_windows"] and short_pass}


def _evaluate(evidence: dict, config: dict, inherited: dict, fitted: dict) -> None:
    data, run = config["windows"], config["forecast"]
    dt = data["bin_s"]
    eta = -math.expm1(-math.log(2) * dt / run["half_life_s"])
    mean = np.asarray(fitted["fit_mean_hz_per_unit"])
    scale = np.asarray(fitted["fit_scale_hz_per_unit"])
    frozen = fitted["fit_models_in_z"][run["model_arm"]]
    model = m1.GaussianAR(np.asarray(frozen["a"]), np.asarray(frozen["q"]))
    groups = {"primary": inherited["forecast"]["primary_leads_bins"], "secondary": inherited["forecast"]["secondary_leads_bins"]}
    moments = m1._moments(model, set(groups["primary"] + groups["secondary"]))
    kernels, covs_hz = {}, {}
    for h, (power, cov) in moments.items():
        chol = np.linalg.cholesky(cov)
        nll_norm = len(scale)/2 * math.log(2*math.pi) + float(np.log(np.diag(chol)*scale).sum())
        kernels[h] = (power, chol, m1.Z90*np.sqrt(np.diag(cov)), nll_norm)
        covs_hz[str(h)] = (cov * np.outer(scale,scale)).tolist()
    gen = config["generation"]
    pairs = data["pairs"]
    length = (pairs[0]["evaluation_s"][1] - pairs[0]["evaluation_s"][0]) // dt
    draws, dim = gen["draws"], len(scale)
    rng = np.random.Generator(np.random.PCG64(gen["seed"]))
    stationary = m1._stationary(model)
    residuals = m1._unconditional_paths(model, stationary, rng.standard_normal((draws,dim)),
                                       rng.standard_normal((draws,length-1,dim)))
    pair_distance = float(np.linalg.norm(residuals[:draws//2]-residuals[draws//2:], axis=(-2,-1)).mean())
    paths_frozen = residuals*scale + mean
    gen_cfg = inherited["generation"]
    fixed_features = m1._features(paths_frozen, gen_cfg, dt)
    base_negative = float((paths_frozen < 0).mean())
    windows, outcomes = evidence["windows"], []
    if len(windows) != 2*len(pairs):
        raise IntakeError("Incomplete locked calibration/evaluation pair list")
    for i, (prefix, test) in enumerate(zip(windows[::2], windows[1::2])):
        pair = pairs[i]
        if prefix["session_s_half_open"] != pair["calibration_s"] or test["session_s_half_open"] != pair["evaluation_s"]:
            raise IntakeError("Calibration prefix and evaluation window identity do not match the lock")
        cal, observed = (np.asarray(b["panel_counts_by_bin"])/(dt*data["units_per_region"]) for b in (prefix,test))
        test_z = (observed-mean)/scale
        b_end, b = _track((cal-mean)/scale,test_z,eta)
        forecast = _forecast(test_z,b,scale,kernels,pair["evaluation_s"][0],groups)
        generation = _generation_contrast(residuals,paths_frozen,mean,scale,b_end,observed,fixed_features,
                                          gen_cfg,dt,pair_distance,base_negative)
        outcomes.append({**pair,"mean_offset_at_calibration_end_hz_per_unit": (b_end*scale).tolist(),
                         "mean_offset_through_each_eval_bin_hz_per_unit": (b*scale).tolist(),
                         "forecast": forecast,"generation": generation})
    tol = inherited["acceptance"]["numeric_abs_tol"]
    worst_shift_error = max(x for pair in outcomes for x in pair["generation"]["within_path_max_abs_delta"].values())
    lyapunov_error = float(np.abs(stationary - model.a@stationary@model.a.T - model.q).max())
    passed = worst_shift_error <= tol and lyapunov_error <= tol
    evidence.update(mean_update_weight=eta, shared_covariance_hz2_by_lead=covs_hz, pairs=outcomes,
                    acceptance={"engineering_pass": passed, "model_refit": False, "n_window_pairs": len(outcomes),
                                "max_within_path_translation_error": worst_shift_error, "stationary_lyapunov_error": lyapunov_error})
    if passed:
        evidence["decision"] = _decision([pair["forecast"]["nll_gain_nats"] for pair in outcomes], run, config["decision"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    config = m1._pinned_json(PROTOCOL, PROTOCOL_SHA256)
    output = m1.ROOT / config["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked M1 mean calibration: {output.name}")

    from pyarrow import ArrowInvalid

    prior, policy = m0.load_protocol(), config["transport"]
    original, fitted, archive, panel, pin, previous_transport = temporal._frozen_inputs(config)
    earlier = _previous_temporal(config, archive)
    if earlier["m0_results_sha256"] != original["data"]["sha256"]:
        raise IntakeError("Prior M1 temporal study uses another M0 input")
    windows = _new_windows(config["windows"])
    acquisition = {"windows": dict(config["windows"], session_axis_half_open_s=windows), "transport": policy}
    budget = dict(prior["budget"],max_http_gets=policy["max_http_gets"],max_total_bytes=policy["max_total_bytes"])
    client = src.PublicSources(args.cache,prior["sources"]["bucket"],budget)
    path = Path(__file__).resolve()
    result = {"schema": "magi_hg.m1_ibl.mean_calibration.results.v1", "protocol_sha256": PROTOCOL_SHA256,
              "runner_sha256": temporal._sha(path), "runner_path": str(path.relative_to(m1.ROOT)),
              "sources": config["sources"], "frozen_model": config["forecast"]["model_arm"], "identity": earlier["identity"],
              "m0_archive_sha256": original["data"]["sha256"], "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "versions": {k:version(k) for k in ("numpy", "pyarrow")},
              "acceptance": {"engineering_pass": False, "model_refit": False}}
    try:
        temporal._intake(client,acquisition,archive,panel,pin,previous_transport,prior,result)
        _verify_temporal_ranges(client.ledger, earlier["remote"]["objects"])
        if all(row["coverage_pass"] for row in result["windows"]):
            _evaluate(result,config,original,fitted)
    except (IntakeError, URLError, TimeoutError, ArrowInvalid) as exc:
        result["issue"] = str(exc)
    result["remote"] = {"get_count": client.request_count,"bytes_received": client.bytes_received,
                        "objects": client.ledger,
                        "sorted_bytes": sum(row["bytes"] for row in client.ledger if "byte_range_half_open" in row)}
    text = json.dumps(result,indent=2,allow_nan=False) + "\n"
    with output.open("x",encoding="utf-8") as file:
        file.write(text)
    print(f"[M1 mean] engineering pass={result['acceptance']['engineering_pass']}; {output.relative_to(m1.ROOT)}")
    if not result["acceptance"]["engineering_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
