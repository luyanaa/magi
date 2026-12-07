"""MAGI-HG PG2: locked free generation with slow/fast and matched residual arms."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist, pdist

from . import pg1_structured_ou as pg1
from . import z1_p_preprocessing_causality as z1p

ROOT = pg1.ROOT
PROTOCOL = ROOT / "results/magi_hg/pg2_v1_protocol.json"
PROTOCOL_SHA256 = "5817dbda3152f576a28afcf5945f2419d233d75f150cf1ff15583d7c83cf1d0c"
DIAGONAL = "diagonal_ou"
SLOW_FAST = "slow_fast"
WHITE = "slow_fast_white"
COLORED = "slow_fast_colored"


def _load_protocol(path: Path = PROTOCOL) -> dict:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("PG2 protocol does not match its pre-run lock")
    return json.loads(payload)


def _inherited_protocol(lock: dict) -> dict:
    for key in ("protocol", "loader"):
        if hashlib.sha256((ROOT / lock[f"{key}_path"]).read_bytes()).hexdigest() != lock[f"{key}_sha256"]:
            raise ValueError(f"PG1 {key} does not match the PG2 input lock")
    return pg1._load_protocol(ROOT / lock["protocol_path"])


def _origins(split: list[int], steps: int, count: int) -> np.ndarray:
    grid = pg1._origins(split, steps, steps)
    if len(grid) < count:
        raise ValueError("Insufficient nonoverlapping origins for locked PG2")
    return grid[np.linspace(0, len(grid) - 1, count, dtype=int)]


def _prefix_anchor(context: np.ndarray, chart: dict, stop: int, rank: int, dt: float, tau: float) -> np.ndarray:
    # Linear projection commutes with the fixed causal EWMA, so smooth only four scores.
    weights = chart["V"][:, :rank] / chart["scale"][:, None]
    projected = context[:stop] @ weights - chart["center"] @ weights
    return z1p._causal_ewma_baseline(projected, dt, tau)


@dataclass(frozen=True)
class Generator:
    rho: np.ndarray
    residual_F: np.ndarray
    residual_chol: np.ndarray
    readout: np.ndarray  # (stochastic coordinate, held-out probe)
    probe_sd: np.ndarray


def _fit_generator(train: np.ndarray, at_origins: np.ndarray, probe_fit: np.ndarray, macro_dim: int,
                   dt: float, damping: list[float], design: dict) -> tuple[Generator, np.ndarray]:
    center = train.mean(axis=0)
    fit = train - center
    initials = at_origins - center
    macro_std = np.maximum(fit[:, :macro_dim].std(axis=0), design["scale_floor"])
    fit[:, :macro_dim] /= macro_std
    initials[:, :macro_dim] /= macro_std

    macro_x = fit[:-1, :macro_dim]
    macro_y = fit[1:, :macro_dim]
    lag = np.einsum("td,td->d", macro_x, macro_y)
    energy = np.einsum("td,td->d", macro_x, macro_x)
    rho = np.clip(lag / energy, np.exp(-dt * damping[1]), np.exp(-dt * damping[0]))

    residual_dim = train.shape[1] - macro_dim
    I = np.eye(residual_dim)
    F = np.zeros_like(I)
    Q_chol = I
    if residual_dim:
        raw = fit[:, macro_dim:]
        scale = np.linalg.cholesky(raw.T @ raw / len(raw) + design["residual_cov_ridge"] * I)
        fit[:, macro_dim:] = solve_triangular(scale, raw.T, lower=True).T
        initials[:, macro_dim:] = solve_triangular(scale, initials[:, macro_dim:].T, lower=True).T
        previous, following = fit[:-1, macro_dim:], fit[1:, macro_dim:]
        F = np.linalg.solve(previous.T @ previous / len(previous) + design["residual_var_ridge"] * I,
                            previous.T @ following / len(previous)).T
        norm = np.linalg.norm(F, ord=2)
        if norm > design["residual_contraction_cap"]:
            F *= design["residual_contraction_cap"] / norm
        Q_chol = np.linalg.cholesky(I - F @ F.T)

    readout = np.linalg.lstsq(fit, probe_fit, rcond=None)[0]
    errors = probe_fit - fit @ readout
    variance = np.maximum(np.einsum("tc,tc->c", errors, errors) / len(errors), design["probe_variance_floor"])
    return Generator(rho, F, Q_chol, readout, np.sqrt(variance)), initials


def _white_control(model: Generator) -> Generator:
    return replace(model, residual_F=np.zeros_like(model.residual_F), residual_chol=np.eye(len(model.residual_F)))


def _rollout(model: Generator, initial: np.ndarray | None, frames: int, draws: int,
             rng: np.random.Generator) -> np.ndarray:
    d = len(model.readout)
    macro_dim = len(model.rho)
    state = rng.standard_normal((draws, frames, d))
    previous = rng.standard_normal((draws, d)) if initial is None else initial
    macro_q_sd = np.sqrt(1.0 - model.rho**2)
    colored = np.any(model.residual_F)
    for t in range(frames):
        current = state[:, t, :]
        current[:, :macro_dim] *= macro_q_sd
        current[:, :macro_dim] += previous[..., :macro_dim] * model.rho
        if colored:
            current[:, macro_dim:] = (previous[..., macro_dim:] @ model.residual_F.T
                                      + current[:, macro_dim:] @ model.residual_chol.T)
        previous = current
    paths = (state.reshape(-1, d) @ model.readout).reshape(draws, frames, -1)
    measurement = rng.standard_normal(paths.shape)
    measurement *= model.probe_sd
    paths += measurement
    return paths


def _path_statistics(paths: np.ndarray, scoring: dict) -> dict:
    draws, frames, _ = paths.shape
    amplitude = np.sqrt(np.einsum("mtc,mtc->c", paths, paths) / (draws * frames))
    centered = paths - paths.mean(axis=1, keepdims=True)
    k = scoring["spatial_probe_prefix"]
    spatial = centered[:, :, :k].reshape(draws * frames, k)
    cov = (spatial.T @ spatial) / (draws * (frames - 1))
    lag_cov = np.stack([np.einsum("mtc,mtc->c", centered[:, lag:], centered[:, :-lag]) / (draws * (frames - lag))
                        for lag in scoring["lags_frames"]])
    variance = np.einsum("mtc,mtc->c", centered, centered) / (draws * frames)
    floor = scoring["epsilon_variance"]
    subset = centered[:, :, :scoring["psd_probe_prefix"]] * np.hanning(frames)[None, :, None]
    power = np.square(np.abs(np.fft.rfft(subset, axis=1)[:, 1:, :])).mean(axis=0)
    power[:len(power) - int(frames % 2 == 0)] *= 2.0
    return {
        "amplitude": amplitude,
        "spatial_cov": cov,
        "temporal_cov": lag_cov,
        "acf": lag_cov / np.maximum(variance, floor),
        "psd": power / np.maximum(power.sum(axis=0), floor),
        "tail": float(np.mean(np.abs(paths) > scoring["diagnostic_tail_fit_sd"])),
    }


@dataclass(frozen=True)
class Ensemble:
    flat: np.ndarray
    half_pair_distance: float
    statistics: dict


def _ensemble(paths: np.ndarray, scoring: dict) -> Ensemble:
    flat = paths.reshape(len(paths), -1)
    return Ensemble(flat, float(0.5 * pdist(flat).mean()), _path_statistics(paths, scoring))


def _score(ens: Ensemble, truth: np.ndarray, reference: dict) -> dict[str, float]:
    pred = ens.statistics
    errors = {key: float(np.sqrt(np.mean(np.square(pred[key] - reference[key]))))
              for key in ("amplitude", "spatial_cov", "temporal_cov", "acf")}
    return {
        **errors,
        "path_es": float((cdist(ens.flat, truth.reshape(1, -1)).mean() - ens.half_pair_distance) / np.sqrt(truth.size)),
        "psd_tv": float(0.5 * np.abs(pred["psd"] - reference["psd"]).sum(axis=0).mean()),
        "tail_rate": pred["tail"],
        "reference_tail_rate": reference["tail"],
    }


def _window_summary(windows: list[dict[str, float]]) -> dict:
    return {"mean": {key: float(np.mean([row[key] for row in windows])) for key in windows[0]}, "windows": windows}


def _score_model(model: Generator, starts: np.ndarray, truths: list, stationary_truths: list,
                 origins: np.ndarray, fish_idx: int, protocol: dict) -> tuple[dict, dict]:
    cfg, stat = protocol["rollout"], protocol["scoring"]
    slots = len(model.readout)

    def rng(regime: int, frame: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([cfg["seed"], fish_idx, slots, regime, frame]))

    conditional = []
    for origin, initial, (target, reference) in zip(origins, starts, truths, strict=True):
        sampled = _rollout(model, initial, cfg["conditional_frames"], cfg["draws"], rng(0, int(origin)))
        conditional.append(_score(_ensemble(sampled, stat), target, reference))
    # The same purely fit-initialized ensemble is compared to all evaluation blocks.
    simulated = _ensemble(_rollout(model, None, cfg["stationary_frames"], cfg["draws"], rng(1, 0)), stat)
    stationary = [_score(simulated, target, reference) for target, reference in stationary_truths]
    return _window_summary(conditional), _window_summary(stationary)


def _numeric(model: Generator, basis: np.ndarray, arm: str, proto: dict) -> dict:
    tol = proto["acceptance"]["numeric_tolerance"]
    r = len(model.residual_F)
    ortho = float(np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1]))))
    residual_norm = float(np.linalg.norm(model.residual_F, ord=2)) if r else 0.0
    F, L = model.residual_F, model.residual_chol
    stationary_defect = float(np.linalg.norm(F @ F.T + L @ L.T - np.eye(r)))
    macro_rho = float(model.rho.max())
    return {
        "macro_slots": len(model.rho),
        "explicit_slow_slots": 0 if arm == DIAGONAL else proto["design"]["slow_rank"],
        "residual_slots": r,
        "persistent_slots": len(model.rho) if arm == WHITE else len(model.readout),
        "input_chart_orthogonality_max_abs": ortho,
        "macro_radius": macro_rho,
        "residual_norm": residual_norm,
        "residual_stationary_defect_fro": stationary_defect,
        "probe_variance_mean": float(np.mean(np.einsum("sc,sc->c", model.readout, model.readout) + model.probe_sd**2)),
        "pass": bool(ortho <= tol and macro_rho < 1 and model.rho.min() > 0
                     and residual_norm <= proto["design"]["residual_contraction_cap"] + tol and stationary_defect <= tol),
    }


def _fit_score_fish(context: np.ndarray, probes: np.ndarray, fish_idx: int, inherited: dict, proto: dict) -> dict:
    spec, design, cfg = inherited["data"], proto["design"], proto["rollout"]
    fit_stop, dt = spec["fit_frames"][1], spec["dt_s"]
    d_max, slow = design["primary_total_slots"], design["slow_rank"]
    chart = z1p.fit_arm_chart_and_ou(context, "raw_slow_drift", fit_stop, rank=d_max, slow_rank=slow,
                                   dt_s=dt, seed=spec["roi_seed_first_fish"] + fish_idx)
    origins = _origins(spec["eval_frames"], cfg["conditional_frames"], cfg["conditional_origins_per_fish"])
    orig_scores = pg1._project_origins(context, origins, chart, np.ones(d_max))
    anchor = _prefix_anchor(context, chart, int(origins[-1]) + 1, slow, dt, design["anchor_tau_s"])
    raw_fit = chart["z_train"]
    anchored_fit = np.c_[anchor[:fit_stop], raw_fit[:, slow:]]
    anchored_starts = np.c_[anchor[origins], orig_scores[:, slow:]]
    probe_raw_fit = probes[:fit_stop]
    probe_std = probes - probe_raw_fit.mean(axis=0, dtype=np.float64)
    probe_std /= np.maximum(probe_raw_fit.std(axis=0, dtype=np.float64), design["scale_floor"])
    probe_fit = probe_std[:fit_stop]
    stat = proto["scoring"]

    def reference(window: np.ndarray) -> tuple[np.ndarray, dict]:
        return window, _path_statistics(window[None, :, :], stat)

    truths = [reference(probe_std[o + 1:o + 1 + cfg["conditional_frames"]]) for o in origins]
    n_long = cfg["stationary_frames"]
    eval_start, eval_stop = spec["eval_frames"]
    blocks = [(o, o + n_long) for o in range(eval_start, eval_stop - n_long + 1, n_long)]
    stationary_truths = [reference(probe_std[a:b]) for a, b in blocks]
    damping = inherited["fit"]["damping_rates_per_s"]
    budgets = {}
    for d in (d_max, *design["sensitivity_total_slots"]):
        r = design["residual_rank_by_total"][str(d)]
        diagonal = _fit_generator(raw_fit[:, :d], orig_scores[:, :d], probe_fit, d, dt, damping, design)
        slow_fast = _fit_generator(anchored_fit[:, :d], anchored_starts[:, :d], probe_fit, d, dt, damping, design)
        colored, color_starts = _fit_generator(anchored_fit[:, :d], anchored_starts[:, :d], probe_fit, d - r,
                                               dt, damping, design)
        arms = {DIAGONAL: diagonal, SLOW_FAST: slow_fast, WHITE: (_white_control(colored), color_starts),
                COLORED: (colored, color_starts)}
        rows = {}
        for arm, (model, starts) in arms.items():
            conditional, stationary = _score_model(model, starts, truths, stationary_truths, origins, fish_idx, proto)
            rows[arm] = {"numeric": _numeric(model, chart["V"][:, :d], arm, proto),
                         "conditional": conditional, "stationary": stationary}
        budgets[str(d)] = rows
    return {"conditional_origins": origins.tolist(), "stationary_eval_blocks": blocks, "budgets": budgets}


def _accept(fish: dict, proto: dict) -> dict:
    design, gates, limits = proto["design"], proto["acceptance"], proto["scoring"]["limits"]
    absolute = {fid: {budget: {arm: {key: row["conditional"]["mean"][key] <= limit for key, limit in limits.items()}
                               for arm, row in rows.items()} for budget, rows in entry["budgets"].items()}
                for fid, entry in fish.items()}
    primary = str(design["primary_total_slots"])
    promotion = {SLOW_FAST: {}, COLORED: {}}
    mechanism = {}

    def improvement(candidate: float, base: float, minimum: float) -> bool:
        return base > 0 and candidate <= base * (1.0 - minimum)

    for fid, report in fish.items():
        rows = report["budgets"][primary]
        metrics = {arm: row["conditional"]["mean"] for arm, row in rows.items()}
        for arm, comparators in ((SLOW_FAST, (DIAGONAL,)), (COLORED, (DIAGONAL, WHITE))):
            checks = {"numeric": rows[arm]["numeric"]["pass"], **absolute[fid][primary][arm]}
            checks.update({f"path_energy_vs_{base}": improvement(metrics[arm]["path_es"], metrics[base]["path_es"],
                                                                  gates["min_conditional_energy_gain_fraction"])
                           for base in comparators})
            promotion[arm][fid] = {"pass": all(checks.values()), "checks": checks}
        color, white = metrics[COLORED], metrics[WHITE]
        checks = {"numeric": rows[COLORED]["numeric"]["pass"] and rows[WHITE]["numeric"]["pass"],
                  "temporal_cov_vs_white": improvement(color["temporal_cov"], white["temporal_cov"],
                                                       gates["min_color_temporal_gain_fraction"]),
                  "path_energy_guard_vs_white": color["path_es"] <= white["path_es"] * (1.0 + gates["max_color_energy_increase_fraction"])}
        mechanism[fid] = {"pass": all(checks.values()), "checks": checks}

    def aggregate(per_fish: dict) -> dict:
        return {"pass": all(per_fish[fid]["pass"] for fid in pg1.DEVELOPMENT_FISH), "fish": per_fish}

    return {"absolute_gates_by_fish_and_budget": absolute,
            "promotion": {arm: aggregate(rows) for arm, rows in promotion.items()},
            "coloring_signal": aggregate(mechanism)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Verified Z1-P two-fish development cache")
    args = parser.parse_args()
    proto = _load_protocol()
    output = ROOT / proto["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked PG2 result: {output.name}")
    inherited = _inherited_protocol(proto["input_lock"])
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    fish = {}
    for i, fid in enumerate(pg1.DEVELOPMENT_FISH):
        context, probes, provenance = pg1._read_development_fish(args.cache, inherited["data"], i)
        fish[fid] = {**provenance, **_fit_score_fish(context, probes, i, inherited, proto)}
    helper = Path(z1p.__file__).resolve()
    sources = (Path(__file__).resolve(), Path(pg1.__file__).resolve(), helper,
               helper.with_name("z1_dimension_scan.py"), helper.with_name("z1_calcium_models.py"))
    report = {"schema": "magi_hg.pg2.results.v1", "protocol_sha256": PROTOCOL_SHA256,
              "input_protocol_sha256": proto["input_lock"]["protocol_sha256"],
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
              "runtime": {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "h5py", "hdf5plugin")}},
              "started_at_utc": started_at, "elapsed_s": time.monotonic() - started,
              "fish": fish, "acceptance": _accept(fish, proto)}
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(encoded)
    print(f"[PG2] wrote {output.relative_to(ROOT)} ({report['elapsed_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
