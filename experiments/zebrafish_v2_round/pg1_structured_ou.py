"""MAGI-HG PG1: one locked, development-only comparison of structured OU drifts."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.linalg import expm, expm_frechet, solve_continuous_lyapunov
from scipy.optimize import minimize

from decoder.continuous_time_prior import compute_semigroup_errors
from . import z1_p_preprocessing_causality as z1p

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "results/magi_hg/pg1_v1_protocol.json"
PROTOCOL_SHA256 = "19b43436e8b9cc398e498d2b0a12975addd7ea1c866ddf97b66f75001a6590ce"
DEVELOPMENT_FISH = ("5112020_f0_ok", "5112020_f1_ok")
DIAGONAL = "diagonal_ou"
COUPLED = "coupled_dissipative_r2"
OSCILLATORY = "oscillatory_blocks"
LEGACY = "diagonal_ou_moments_ref"


def _load_protocol(path: Path = PROTOCOL) -> dict:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("PG1 protocol does not match its pre-run lock")
    return json.loads(payload)


def _panels(train: np.ndarray, spec: dict, fish_idx: int) -> tuple[np.ndarray, np.ndarray]:
    valid = z1p.filter_train_rois(train, len(train))
    probe_start = spec["historical_design_count"]
    probe_stop = probe_start + spec["probe_rois"]
    if len(valid) < probe_stop:
        raise ValueError("Insufficient fit-valid ROIs for the locked panels")
    shuffled = np.random.default_rng(spec["roi_seed_first_fish"] + fish_idx).permutation(valid)
    return np.sort(shuffled[:spec["context_rois"]]), np.sort(shuffled[probe_start:probe_stop])


def _read_development_fish(cache: Path, spec: dict, fish_idx: int) -> tuple[np.ndarray, np.ndarray, dict]:
    entry = spec["fish"][fish_idx]
    if entry["id"] != DEVELOPMENT_FISH[fish_idx]:
        raise ValueError("PG1 only permits its two ordered development fish")
    directory = cache / entry["id"]
    path = directory / "traces.h5"
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("PG1 does not follow links to development traces")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != entry["traces_sha256"]:
        raise ValueError(f"Development trace SHA-256 mismatch: {entry['id']}")

    import hdf5plugin  # noqa: F401, registers the trace codec
    import h5py

    with h5py.File(path, "r") as handle:
        traces = handle["traces"]
        if traces.shape != (entry["rois"], spec["eval_frames"][1]) or traces.dtype != np.float32:
            raise ValueError(f"Unexpected development trace shape or dtype: {entry['id']}")
        fit_start, fit_stop = spec["fit_frames"]
        context, probes = _panels(traces[:, fit_start:fit_stop].T, spec, fish_idx)
        # Read only the selected rows outside the training prefix, in storage order.
        selected = np.sort(np.r_[context, probes])
        series = traces[selected, :].T
    if not np.isfinite(series).all():
        raise ValueError(f"Non-finite value in the locked panels: {entry['id']}")
    audit = {"traces_sha256": digest, "context_roi_indices": context.tolist(), "probe_roi_indices": probes.tolist()}
    return series[:, np.searchsorted(selected, context)], series[:, np.searchsorted(selected, probes)], audit


def _origins(split: list[int], longest: int, stride: int) -> np.ndarray:
    start, stop = split
    if start + longest >= stop:
        raise ValueError("No complete forecast horizon in the split")
    return np.arange(start, stop - longest, stride)


@dataclass(frozen=True)
class DriftFit:
    F: np.ndarray
    iterations: int = 0
    optimizer_failures: tuple[str, ...] = ()


def _diagonal(past: np.ndarray, cross: np.ndarray, dt: float, limits: list[float]) -> np.ndarray:
    rho = np.clip(cross.diagonal() / past.diagonal(), np.exp(-dt * limits[1]), np.exp(-dt * limits[0]))
    return -np.log(rho) / dt


def _loss_gradient(F: np.ndarray, past: np.ndarray, cross: np.ndarray, dt: float,
                   *, symmetric: bool = False) -> tuple[float, np.ndarray]:
    """Exact one-step loss minus its constant future-energy term, and adjoint gradient."""
    if symmetric:
        rates, V = np.linalg.eigh(F * dt)
        exp_rates = np.exp(rates)
        A = (V * exp_rates) @ V.T
    else:
        A = expm(F * dt)
    predicted_moment = A @ past
    G = predicted_moment - cross
    loss = float(np.sum(A * (0.5 * predicted_moment - cross)))
    if not symmetric:
        return loss, dt * expm_frechet(F.T * dt, G, compute_expm=False)
    # Divided difference of exp, with its exact repeated-eigenvalue limit.
    distance = np.abs(rates[:, None] - rates[None, :])
    ratio = np.divide(-np.expm1(-distance), distance, out=np.ones_like(distance), where=distance != 0)
    divided = np.maximum(exp_rates[:, None], exp_rates[None, :]) * ratio
    rotated_gradient = V.T @ (0.5 * (G + G.T)) @ V
    return loss, dt * (V @ (divided * rotated_gradient) @ V.T)


def _fit_coupled(past: np.ndarray, cross: np.ndarray, rates: np.ndarray, dt: float, cfg: dict) -> DriftFit:
    d, rank = len(rates), cfg["coupling_rank"]
    penalty = cfg["coupling_penalty"]
    _, grad0 = _loss_gradient(-np.diag(rates), past, cross, dt, symmetric=True)
    _, directions = np.linalg.eigh(grad0)
    U0 = cfg["coupling_init_per_column_s_inv_sqrt"] * directions[:, -rank:]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        U = theta[d:].reshape(d, rank)
        F = -np.diag(theta[:d]) - U @ U.T
        loss, G = _loss_gradient(F, past, cross, dt, symmetric=True)
        gram = U.T @ U
        return loss + penalty * np.sum(gram**2), np.r_[-G.diagonal(), (-2 * G @ U + 4 * penalty * (U @ gram)).ravel()]

    bounds = [tuple(cfg["damping_rates_per_s"])] * d + [(None, None)] * (d * rank)
    res = minimize(objective, np.r_[rates, U0.ravel()], jac=True, method="L-BFGS-B", bounds=bounds,
                   options=cfg["optimizer"])
    U = res.x[d:].reshape(d, rank)
    return DriftFit(-np.diag(res.x[:d]) - U @ U.T, int(res.nit), () if res.success else (str(res.message),))


def _oscillator(parameters: np.ndarray) -> np.ndarray:
    a, b, omega = parameters
    return np.array([[-a, -omega], [omega, -b]])


def _fit_oscillatory(past: np.ndarray, cross: np.ndarray, rates: np.ndarray, dt: float, cfg: dict) -> DriftFit:
    omega_cap = cfg["omega_nyquist_fraction"] * np.pi / dt
    bounds = [tuple(cfg["damping_rates_per_s"])] * 2 + [(-omega_cap, omega_cap)]
    penalty = cfg["coupling_penalty"]
    F = np.zeros_like(past)
    iterations, failures = 0, []
    for i in range(0, len(rates), 2):
        block = slice(i, i + 2)
        past_block, cross_block = past[block, block], cross[block, block]

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            omega = theta[2]
            loss, G = _loss_gradient(_oscillator(theta), past_block, cross_block, dt)
            return loss + 2 * penalty * omega**2, np.array(
                [-G[0, 0], -G[1, 1], G[1, 0] - G[0, 1] + 4 * penalty * omega]
            )

        res = minimize(objective, np.r_[rates[block], 0.0], jac=True, method="L-BFGS-B", bounds=bounds,
                       options=cfg["optimizer"])
        iterations += int(res.nit)
        if not res.success:
            failures.append(f"pair {i // 2}: {res.message}")
        F[block, block] = _oscillator(res.x)
    return DriftFit(F, iterations, tuple(failures))


def _step(F: np.ndarray, stationary: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
    A = expm(F * duration)
    Q = stationary - A @ stationary @ A.T
    return A, 0.5 * (Q + Q.T)


def _task_gain(A: np.ndarray, H: np.ndarray, steps: int, rank_tol: float) -> float | None:
    eig, V = np.linalg.eigh(H.T @ H / len(H))
    if eig[0] <= rank_tol * eig[-1]:
        return None
    sqrt = np.sqrt(eig)
    step = sqrt[:, None] * (V.T @ A @ V) / sqrt[None, :]
    power = step
    worst = np.linalg.norm(power, ord=2)
    for _ in range(1, steps):
        power = step @ power
        worst = max(worst, np.linalg.norm(power, ord=2))
    return float(worst)


def _project_origins(context: np.ndarray, origins: np.ndarray, chart: dict, latent_scale: np.ndarray) -> np.ndarray:
    current = (context[origins] - chart["center"]) / chart["scale"]
    return (current @ chart["V"]) / latent_scale


def _score_split(z_origin: np.ndarray, probes: np.ndarray, origins: np.ndarray, readout: np.ndarray,
                 noise: np.ndarray, steps: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict:
    scores = {}
    for h, (A, Q) in steps.items():
        predicted = (z_origin @ A.T) @ readout.T
        error2 = np.square(predicted - probes[origins + h])
        variance = np.sum((readout @ Q) * readout, axis=1) + noise
        z2 = error2 / variance
        scores[str(h)] = {
            "rmse": float(np.sqrt(error2.mean())),
            "marginal_nll": float(0.5 * (z2.mean() + np.log(2.0 * np.pi * variance).mean())),
            "marginal_coverage90": float((z2 <= 1.6448536269514722**2).mean()),
        }
    return scores


def _score_arm(fit: DriftFit, z_fit: np.ndarray, probes: np.ndarray, H: np.ndarray, noise: np.ndarray,
               diffusion: np.ndarray, origins: dict[str, np.ndarray], origin_z: dict[str, np.ndarray], proto: dict) -> dict:
    cfg, acceptance, design = proto["fit"], proto["acceptance"], proto["design"]
    dt = proto["data"]["dt_s"]
    F = fit.F
    P = solve_continuous_lyapunov(F, -diffusion)
    P = 0.5 * (P + P.T)
    advance = lambda duration: _step(F, P, duration)
    A, Q1 = advance(dt)
    horizons = design["horizons_frames"]
    steps = {h: advance(dt * h) for h in horizons}
    eig = np.linalg.eigvals(F)
    dissipative_rate = float(np.linalg.eigvalsh(-0.5 * (F + F.T))[0])
    lyapunov_residual = float(np.linalg.norm(F @ P + P @ F.T + diffusion))
    min_q = min(float(np.linalg.eigvalsh(Q)[0]) for Q in [Q1, *(p[1] for p in steps.values())])
    first = acceptance["semigroup_first_s"]
    semigroup = compute_semigroup_errors(advance, first, dt * max(horizons) - first)
    tol = acceptance["numeric_abs_tol"]
    angular = sorted(float(f) for f in eig.imag if f > tol)
    min_angular = 2 * np.pi * acceptance["resolved_min_cycles_over_fit"] / (dt * len(z_fit))
    max_angular = acceptance["resolved_max_omega_fraction_of_cap"] * cfg["omega_nyquist_fraction"] * np.pi / dt
    return {
        "fit_one_step_latent_mse": float(np.square(z_fit[:-1] @ A.T - z_fit[1:]).mean()),
        "optimizer_iterations": fit.iterations,
        "optimizer_failures": list(fit.optimizer_failures),
        "numeric": {
            "dissipative_rate_per_s": dissipative_rate,
            "max_real_eigenvalue_per_s": float(eig.real.max()),
            "lyapunov_residual_fro": lyapunov_residual,
            "min_discrete_q_eigenvalue": min_q,
            **semigroup,
            "task_gain": _task_gain(A, H, max(horizons), acceptance["task_metric_rank_tol_rel"]),
            "positive_angular_frequencies_rad_per_s": angular,
            "resolved_pairs": sum(1 for value in angular if min_angular <= value <= max_angular),
            "pass": bool(not fit.optimizer_failures and dissipative_rate >= cfg["damping_rates_per_s"][0] - tol
                         and lyapunov_residual <= tol and min_q >= -tol
                         and semigroup["transition_semigroup_err"] <= tol
                         and semigroup["cov_semigroup_err"] <= tol),
        },
        **{split: _score_split(origin_z[split], probes, starts, H, noise, steps) for split, starts in origins.items()},
    }


def _fit_score_fish(context: np.ndarray, hidden: np.ndarray, fish_idx: int, proto: dict) -> dict:
    data, design, cfg = proto["data"], proto["design"], proto["fit"]
    dt = data["dt_s"]
    fit_stop = data["fit_frames"][1]
    chart = z1p.fit_arm_chart_and_ou(context, "raw_slow_drift", fit_stop, rank=design["primary_dim"],
                                   slow_rank=design["slow_rank"], dt_s=dt, seed=data["roi_seed_first_fish"] + fish_idx)
    unscaled_fit = chart["z_train"]
    latent_scale = np.maximum(unscaled_fit.std(axis=0), design["scale_floor"])
    all_z_fit = unscaled_fit / latent_scale
    hidden_std = (hidden - hidden[:fit_stop].mean(axis=0, dtype=np.float64)) / np.maximum(
        hidden[:fit_stop].std(axis=0, dtype=np.float64), design["scale_floor"]
    )
    origins = {name: _origins(data[f"{name}_frames"], max(design["horizons_frames"]), design["origin_stride_frames"])
               for name in ("cal", "eval")}
    projected = {name: _project_origins(context, starts, chart, latent_scale) for name, starts in origins.items()}
    ranks = {}
    for d in (design["primary_dim"], design["sensitivity_dim"]):
        z_fit = all_z_fit[:, :d]
        origin_z = {name: values[:, :d] for name, values in projected.items()}
        previous, following = z_fit[:-1], z_fit[1:]
        past, cross = previous.T @ previous / len(previous), following.T @ previous / len(previous)
        rates = _diagonal(past, cross, dt, cfg["damping_rates_per_s"])
        innovation = np.maximum(np.square(following - previous * np.exp(-dt * rates)).mean(axis=0),
                                cfg["innovation_var_floor"])
        diffusion = np.diag(2 * rates * innovation / -np.expm1(-2 * dt * rates))
        H = np.linalg.lstsq(z_fit, hidden_std[:fit_stop], rcond=None)[0].T
        noise = np.maximum(np.square(hidden_std[:fit_stop] - (z_fit @ H.T)).mean(axis=0),
                           cfg["probe_residual_var_floor"])
        fits = {
            DIAGONAL: DriftFit(-np.diag(rates)),
            COUPLED: _fit_coupled(past, cross, rates, dt, cfg),
            OSCILLATORY: _fit_oscillatory(past, cross, rates, dt, cfg),
            LEGACY: DriftFit(-np.diag(1.0 / np.asarray(chart["model"].fitted_decay_s[0][:d]))),
        }
        ranks[str(d)] = {arm: _score_arm(fit, z_fit, hidden_std, H, noise, diffusion, origins, origin_z, proto)
                         for arm, fit in fits.items()}
    return {"origins": {name: starts.tolist() for name, starts in origins.items()}, "ranks": ranks}


def _accept(fish: dict, proto: dict) -> dict:
    limit, design = proto["acceptance"], proto["design"]
    h_long, h_short = str(design["primary_horizon_frames"]), str(design["horizons_frames"][0])
    summary = {}
    for arm in proto["fit"]["arms"][1:]:
        by_fish = {}
        for fish_id, report in fish.items():
            rows = report["ranks"][str(design["primary_dim"])]
            row, matched, legacy = rows[arm], rows[DIAGONAL]["eval"], rows[LEGACY]["eval"]
            ev, numeric = row["eval"], row["numeric"]
            gain = {name: (1 - ev[h_long]["rmse"] / base[h_long]["rmse"] if base[h_long]["rmse"] else None)
                    for name, base in ((DIAGONAL, matched), (LEGACY, legacy))}
            nll_delta = ev[h_long]["marginal_nll"] - matched[h_long]["marginal_nll"]
            checks = {
                "numeric": numeric["pass"],
                "task_gain": numeric["task_gain"] is not None and
                numeric["task_gain"] <= limit["max_task_weighted_homogeneous_gain"],
                "primary_rmse": all(value is not None and value >= limit["min_primary_rmse_gain_fraction_vs_both_diagonals"]
                                    for value in gain.values()),
                "short_rmse": ev[h_short]["rmse"] <= matched[h_short]["rmse"] * (1 + limit["max_short_rmse_increase_fraction_vs_matched_diagonal"]),
                "primary_marginal_nll": nll_delta <= limit["max_primary_marginal_nll_increase_nats_vs_matched_diagonal"],
            }
            if arm == OSCILLATORY:
                checks["resolved_frequency"] = numeric["resolved_pairs"] >= 1
            by_fish[fish_id] = {"checks": checks, "pass": all(checks.values()),
                                "primary_rmse_gain_fraction": gain, "primary_marginal_nll_delta": nll_delta}
        summary[arm] = {"pass": all(by_fish[fish_id]["pass"] for fish_id in DEVELOPMENT_FISH), "fish": by_fish}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Verified Z1-P two-fish development cache")
    args = parser.parse_args()
    proto = _load_protocol()
    output = ROOT / proto["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked PG1 result: {output.name}")
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    fish = {}
    for i, fish_id in enumerate(DEVELOPMENT_FISH):
        x, y, audit = _read_development_fish(args.cache, proto["data"], i)
        fish[fish_id] = {**audit, **_fit_score_fish(x, y, i, proto)}
    helper = Path(z1p.__file__).resolve()
    sources = (Path(__file__).resolve(), helper, helper.with_name("z1_dimension_scan.py"),
               helper.with_name("z1_calcium_models.py"), ROOT / "decoder/continuous_time_prior.py")
    report = {
        "schema": "magi_hg.pg1.results.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "runtime": {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "h5py", "hdf5plugin")}},
        "started_at_utc": started_at,
        "elapsed_s": time.monotonic() - started,
        "fish": fish,
        "acceptance": _accept(fish, proto),
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(encoded)
    print(f"[PG1] wrote {output.relative_to(ROOT)} ({report['elapsed_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
