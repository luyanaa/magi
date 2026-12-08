"""Frozen single-mouse regional-rate forecasts and unconditional generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "results/magi_hg/m1_ibl_v1_protocol.json"
PROTOCOL_SHA256 = "f20f44c26d5bcb110df7b341afd11ccb441dbe92ebe8a4db6311ad22ff403d73"
Z90 = 1.6448536269514722


@dataclass(frozen=True)
class GaussianAR:
    """Column-state transition and innovation covariance in fit z-scores."""

    a: np.ndarray
    q: np.ndarray


def _pinned_json(path: Path, sha256: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Locked SHA-256 mismatch for {path.name}")
    return json.loads(raw)


def _read_session(data: dict) -> dict:
    archive = _pinned_json(ROOT / data["path"], data["sha256"])
    session = archive["session"]
    if (not archive["supplement_acceptance"] or not session["pass"]
            or not session["clock"]["ap_pass"] or not session["clock"]["bpod_pass"]
            or archive["regions_in_column_order"] != data["region_order"]
            or archive["units_per_region"] != data["units_per_region"]
            or any(session[key] != data[key] for key in ("subject", "eid", "pid"))
            or session["probe_name"] != data["probe"]):
        raise ValueError("M0 source no longer matches the sole admissible M1 session")
    edges = np.asarray(session["bin_edges_session_s"])
    start, end = data["session_window_s"]
    n = data["evaluation"][1]
    if (len(edges) != n + 1 or edges[0] != start or edges[-1] != end
            or not np.all(np.diff(edges) == data["bin_s"])):
        raise ValueError("M0 scoring clock/grid does not match the M1 lock")
    panels = [session["selected_panel"][r]["selected_cluster_ids"] for r in data["region_order"]]
    if (any(len(ids) != data["units_per_region"] for ids in panels)
            or len({cid for ids in panels for cid in ids}) != len(panels) * data["units_per_region"]):
        raise ValueError("M0 region panel size or identity is inconsistent")
    return session


def _fit_models(fit: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray, dict[str, GaussianAR]]:
    mean, scale = fit.mean(axis=0), fit.std(axis=0)
    if not (scale > 0.0).all():
        raise ValueError("Constant fit region: standardized dynamics are undefined")
    z = (fit - mean) / scale
    x, y = z[:-1], z[1:]
    eye = np.eye(z.shape[1])
    cap = cfg["transition_norm_cap"]

    def poles(before, after):
        return np.clip((before * after).sum(axis=0) / (before * before).sum(axis=0), 0.0, cap)

    def noise(a):
        error = y - x @ a.T
        return error.T @ error / len(error) + cfg["q_jitter"] * eye

    iid = np.zeros_like(eye)
    diag = np.diag(poles(x, y))
    q_diag_a = noise(diag)
    chart = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    chart_x, chart_y = x @ chart, y @ chart
    shared = (chart * poles(chart_x, chart_y)) @ chart.T
    var = np.linalg.solve(x.T @ x / len(x) + cfg["ridge_per_fit_pair"] * eye, x.T @ y / len(x)).T
    gain = float(np.linalg.norm(var, ord=2))
    if gain > cap:
        var *= cap / gain
    models = {"iid_full": GaussianAR(iid, noise(iid)),
              "diag_ar1_diag_q": GaussianAR(diag, np.diag(np.diag(q_diag_a))),
              "diag_ar1_full_q": GaussianAR(diag, q_diag_a),
              "shared_contrast_full_q": GaussianAR(shared, noise(shared)),
              "ridge_var1_full_q": GaussianAR(var, noise(var))}
    return mean, scale, {name: models[name] for name in cfg["gaussian_arms"]}


def _moments(model: GaussianAR, leads: set[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    a, q = model.a, model.q
    power, cov = np.eye(len(a)), np.zeros_like(q)
    result = {}
    for h in range(1, max(leads) + 1):
        power = a @ power
        cov = a @ cov @ a.T + q
        if h in leads:
            result[h] = power, cov
    return result


def _point_rmse(error: np.ndarray, scale: np.ndarray) -> list[float]:
    return (np.sqrt(np.mean(np.square(error), axis=0)) * scale).tolist()


def _forecast(evaluation_z: np.ndarray, scale: np.ndarray, models: dict[str, GaussianAR],
              first_origin: int, cfg: dict, *, point_only_arm: str) -> dict:
    groups = {"primary": cfg["primary_leads_bins"], "secondary": cfg["secondary_leads_bins"]}
    horizons = set(groups["primary"]) | set(groups["secondary"])
    moments = {name: _moments(model, horizons) for name, model in models.items()}
    scores: dict[str, dict] = {name: {} for name in (*models, point_only_arm)}
    origin_groups = {}
    log_unit_jacobian = float(np.log(scale).sum())
    dimension = len(scale)
    for group, leads in groups.items():
        n = len(evaluation_z) - max(leads)
        if n < 1:
            raise ValueError(f"No matched {group} origins in the locked evaluation block")
        origin_groups[group] = {"leads_bins": leads, "count": n, "first_origin_bin": first_origin,
                                "last_origin_bin": first_origin + n - 1}
        now = evaluation_z[:n]
        for h in leads:
            target = evaluation_z[h:h+n]
            scores[point_only_arm][str(h)] = {"rmse_hz_per_unit": _point_rmse(target - now, scale)}
            for name, by_lead in moments.items():
                a_h, q_h = by_lead[h]
                error = target - now @ a_h.T
                chol = np.linalg.cholesky(q_h)
                whitened = np.linalg.solve(chol, error.T)
                nll = (0.5 * (dimension * math.log(2.0 * math.pi) + np.square(whitened).sum() / n)
                       + np.log(np.diag(chol)).sum() + log_unit_jacobian)
                coverage = (np.abs(error) <= Z90 * np.sqrt(np.diag(q_h))).mean(axis=0)
                scores[name][str(h)] = {"rmse_hz_per_unit": _point_rmse(error, scale),
                                        "joint_nll_nats": float(nll), "marginal_90_coverage": coverage.tolist()}
    return {"origin_groups": origin_groups, "by_arm": scores}


def _stationary(model: GaussianAR) -> np.ndarray:
    a, q = model.a, model.q
    p = np.linalg.solve(np.eye(a.size) - np.kron(a, a), q.ravel()).reshape(a.shape)
    return 0.5 * (p + p.T)


def _unconditional_paths(model: GaussianAR, covariance: np.ndarray, start_noise: np.ndarray,
                         step_noise: np.ndarray) -> np.ndarray:
    draws, steps, dim = step_noise.shape
    initial_chol = np.linalg.cholesky(covariance)
    step_chol = np.linalg.cholesky(model.q)
    paths = np.empty((draws, steps + 1, dim))
    paths[:, 0] = start_noise @ initial_chol.T
    for k in range(steps):
        paths[:, k + 1] = paths[:, k] @ model.a.T + step_noise[:, k] @ step_chol.T
    return paths


def _features(paths: np.ndarray, cfg: dict, dt_s: float) -> dict[str, np.ndarray]:
    n = paths.shape[-2]
    mean = paths.mean(axis=-2)
    centered = paths - mean[..., None, :]
    cov = centered.swapaxes(-2, -1) @ centered / n
    var = np.diagonal(cov, axis1=-2, axis2=-1)
    if not (var > 0.0).all():
        raise ValueError("Constant trajectory: window correlation and spectral fractions are undefined")
    acf = np.stack([(centered[..., lag:, :] * centered[..., :-lag, :]).sum(axis=-2) / (n * var)
                    for lag in cfg["acf_lags_bins"]], axis=-2)
    frequencies = np.fft.rfftfreq(n, d=dt_s)[1:]
    power = np.square(np.abs(np.fft.rfft(centered, axis=-2)[..., 1:, :]))
    if n % 2 == 0:
        power[..., -1, :] *= 0.5  # Factor of two cancels elsewhere in the fraction.
    low = power[..., frequencies <= cfg["psd_low_cutoff_hz"], :].sum(axis=-2) / power.sum(axis=-2)
    corr = cov[..., 0, 1] / np.sqrt(var[..., 0] * var[..., 1])
    return {"mean_hz_per_unit": mean, "population_cov_hz2": cov, "cross_region_corr": corr,
            "acf_lag_by_region": acf, "psd_low_fraction_by_region": low}


def _path_energy(paths: np.ndarray, observed: np.ndarray) -> float:
    half = len(paths) // 2
    to_data = np.linalg.norm(paths - observed, axis=(-2, -1)).mean()
    pairing = np.linalg.norm(paths[:half] - paths[half:], axis=(-2, -1)).mean()
    return float((to_data - 0.5 * pairing) / math.sqrt(observed.size))


def _generate(evaluation: np.ndarray, mean: np.ndarray, scale: np.ndarray, models: dict[str, GaussianAR],
              protocol: dict) -> dict:
    cfg = protocol["generation"]
    draws, steps, dim = cfg["draws"], cfg["path_bins"], evaluation.shape[1]
    if len(evaluation) != steps or draws % 2:
        raise ValueError("Generation feature window or disjoint energy-pair budget disagrees with the lock")
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    start_noise = rng.standard_normal((draws, dim))
    step_noise = rng.standard_normal((draws, steps - 1, dim))
    dt = protocol["data"]["bin_s"]
    observed = _features(evaluation, cfg, dt)
    observed_z = (evaluation - mean) / scale
    outcomes = {}
    for name, model in models.items():
        stationary = _stationary(model)
        paths = _unconditional_paths(model, stationary, start_noise, step_noise)
        score = _path_energy(paths, observed_z)
        paths *= scale
        paths += mean
        features = _features(paths, cfg, dt)
        outcomes[name] = {"stationary_cov_z": stationary.tolist(),
                          "stationary_lyapunov_max_abs_error": float(np.abs(stationary - model.a @ stationary @ model.a.T - model.q).max()),
                          "path_energy_fit_z": score, "negative_rate_fraction": float((paths < 0.0).mean()),
                          "envelope": {key: np.quantile(value, cfg["envelope_quantiles"], axis=0).tolist()
                                       for key, value in features.items()}}
    return {"observed": {k: v.tolist() for k, v in observed.items()}, "by_arm": outcomes}


def _evaluate(rates: list, protocol: dict) -> dict:
    data = protocol["data"]
    if len(rates) != data["evaluation"][1]:
        raise ValueError("Unexpected bin count in the M0 rate archive")
    # Construct only the fit and evaluation arrays; the embargo is never an input.
    fit = np.asarray(rates[slice(*data["fit"])], dtype=np.float64)
    evaluation = np.asarray(rates[slice(*data["evaluation"])], dtype=np.float64)
    for segment in (fit, evaluation):
        if (segment.ndim != 2 or segment.shape[1] != len(data["region_order"])
                or not np.isfinite(segment).all() or (segment < 0.0).any()):
            raise ValueError("Invalid observed regional rates in a locked split")
    mean, scale, models = _fit_models(fit, protocol["model"])
    forecast = _forecast((evaluation - mean) / scale, scale, models, data["evaluation"][0], protocol["forecast"],
                         point_only_arm=protocol["model"]["point_only_arm"])
    generation = _generate(evaluation, mean, scale, models, protocol)
    fitted = {name: {"a": model.a.tolist(), "q": model.q.tolist(), "a_norm_2": float(np.linalg.norm(model.a, ord=2)),
                     "spectral_radius": float(np.abs(np.linalg.eigvals(model.a)).max())} for name, model in models.items()}
    return {"fit_mean_hz_per_unit": mean.tolist(), "fit_scale_hz_per_unit": scale.tolist(),
            "fit_models_in_z": fitted, "forecast": forecast, "generation": generation}


def _acceptance(result: dict, m0: dict, protocol: dict) -> dict:
    tol = protocol["acceptance"]["numeric_abs_tol"]
    cap = protocol["model"]["transition_norm_cap"]
    allowed_models = result["fit_models_in_z"]
    by_arm = result["forecast"]["by_arm"]
    primary = result["forecast"]["origin_groups"]["primary"]
    same_origins = primary["count"] == m0["origin_count"] and primary["first_origin_bin"] == m0["eval_first_bin"]
    matches = {"fit_mean": "iid_full", "persistence": "persistence", "diag_ar1": "diag_ar1_diag_q"}
    max_delta = max(float(np.abs(np.asarray(by_arm[arm][str(h)]["rmse_hz_per_unit"]) -
                                 m0["rmse_hz_by_region"][str(h)][name]).max())
                    for h in primary["leads_bins"] for name, arm in matches.items())
    stable = all(p["a_norm_2"] <= cap + tol and p["spectral_radius"] < 1.0 for p in allowed_models.values())
    lyapunov = max(p["stationary_lyapunov_max_abs_error"] for p in result["generation"]["by_arm"].values())
    return {"same_primary_origins_as_m0": same_origins, "m0_rmse_max_abs_delta_hz": max_delta,
            "contraction_pass": stable, "stationary_max_abs_residual": lyapunov,
            "engineering_baseline_pass": bool(same_origins and max_delta <= tol and stable and lyapunov <= tol),
            "model_promotion_assessed": False}


def main() -> None:
    protocol = _pinned_json(PROTOCOL, PROTOCOL_SHA256)
    output = ROOT / protocol["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked M1 baseline: {output.name}")
    started = datetime.now(timezone.utc).isoformat()
    data = protocol["data"]
    session = _read_session(data)
    result = _evaluate(session["region_rates_hz_per_unit"], protocol)
    checks = _acceptance(result, session["baseline"], protocol)
    path = Path(__file__).resolve()
    result.update({"schema": "magi_hg.m1_ibl.results.v1", "protocol_sha256": PROTOCOL_SHA256,
                   "source_archive_sha256": data["sha256"], "runner_path": str(path.relative_to(ROOT)),
                   "runner_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "numpy_version": np.__version__,
                   "started_at_utc": started, "scope": protocol["scope"], "data": data,
                   "acceptance": checks, "generation_settings": protocol["generation"]})
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(text)
    print(f"[M1 IBL] engineering baseline pass={checks['engineering_baseline_pass']}; {output.relative_to(ROOT)}")
    if not checks["engineering_baseline_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
