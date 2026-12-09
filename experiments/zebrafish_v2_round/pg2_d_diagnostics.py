"""MAGI-HG PG2-D: locked, low-cost attribution diagnostics for the frozen PG2 result.

Four one-component substitutions are pre-locked in results/magi_hg/pg2_d_v1_protocol.json:
OBS-oracle reconstruction floor, initial-state-only assimilation/backcast, per-frame
prior context reset, and train-only proxy-innovation resampling. No diagnostic promotes,
adds slots, or changes the original PG2 gates. Run once after the execution lock.
"""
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
from scipy.linalg import solve_triangular

from . import pg1_structured_ou as pg1
from . import pg2_slow_fast_generation as pg2
from . import z1_p_preprocessing_causality as z1p

ROOT = pg1.ROOT
PROTOCOL = ROOT / "results/magi_hg/pg2_d_v1_protocol.json"
PROTOCOL_SHA256 = "4908e32da0a8ff0a3b045f3fec6efef9458e3039f69aa88ff2c5abee66f9b6b1"
PG2_RESULTS = ROOT / "results/magi_hg/pg2_v1_results.json"
PG2_RESULTS_SHA256 = "aa1f08e7fb4f6ac7af00e8e65f7786209fd27bab9ec2f39535bdde4620126166"
PG2_RUNNER = ROOT / "experiments/zebrafish_v2_round/pg2_slow_fast_generation.py"
PG2_RUNNER_SHA256 = "df9b07a01ddcbeecf1dab91e7d5b75d8c0d48e680fdedbda04e1727378585ebb"
EXECUTION_LOCK = ROOT / "results/magi_hg/pg2_d_v1_execution_lock.json"
OUTPUT = ROOT / "results/magi_hg/pg2_d_v1_results.json"
DIAGONAL = pg2.DIAGONAL
SLOW_FAST = pg2.SLOW_FAST
WHITE = pg2.WHITE
COLORED = pg2.COLORED
ARMS = (DIAGONAL, SLOW_FAST, WHITE, COLORED)
D4_ARMS = (DIAGONAL, SLOW_FAST, COLORED)
METRICS = ("amplitude", "spatial_cov", "temporal_cov", "acf", "path_es", "psd_tv", "tail_rate", "reference_tail_rate")
STATUS_NONCAUSAL = "non-causal reference; not deployable and not promoted"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_checked(path: Path, expected: str, label: str) -> dict:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {digest}")
    return json.loads(payload)


def _load_protocol() -> dict:
    return _load_checked(PROTOCOL, PROTOCOL_SHA256, "PG2-D protocol")


def _load_execution_lock() -> dict:
    if not EXECUTION_LOCK.exists():
        raise FileNotFoundError("The pre-run PG2-D execution lock is missing")
    return json.loads(EXECUTION_LOCK.read_text(encoding="utf-8"))


def _verify_execution_lock(lock: dict) -> None:
    runner = _sha256(Path(__file__).resolve())
    tests = _sha256(ROOT / "tests/test_magi_hg_pg2_d.py")
    if lock.get("protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Execution lock protocol digest mismatch")
    if lock.get("runner_sha256") != runner:
        raise ValueError("Execution lock runner digest mismatch")
    if lock.get("tests_sha256") != tests:
        raise ValueError("Execution lock test digest mismatch")
    for key in ("pg2_protocol_sha256", "pg2_runner_sha256", "pg2_results_sha256", "pg1_protocol_sha256", "pg1_loader_sha256"):
        if not lock.get(key):
            raise ValueError(f"Execution lock missing {key}")


def _verify_frozen(proto: dict) -> tuple[dict, dict]:
    pg2_proto = pg2._load_protocol()
    inherited = pg2._inherited_protocol(pg2_proto["input_lock"])
    frozen = _load_checked(PG2_RESULTS, PG2_RESULTS_SHA256, "Frozen PG2 results")
    expected = {
        "pg2_protocol_sha256": PROTOCOL_SHA256,
        "pg2_runner_sha256": PG2_RUNNER_SHA256,
        "pg2_results_sha256": PG2_RESULTS_SHA256,
        "pg1_protocol_sha256": pg2_proto["input_lock"]["protocol_sha256"],
        "pg1_loader_sha256": pg2_proto["input_lock"]["loader_sha256"],
    }
    expected["pg2_protocol_sha256"] = "5817dbda3152f576a28afcf5945f2419d233d75f150cf1ff15583d7c83cf1d0c"
    for key, value in expected.items():
        if proto["frozen_inputs"][key] != value:
            raise ValueError(f"PG2-D protocol frozen input mismatch: {key}")
    if _sha256(PG2_RUNNER) != PG2_RUNNER_SHA256:
        raise ValueError("Frozen PG2 runner digest mismatch")
    return pg2_proto, inherited


@dataclass(frozen=True)
class FullFit:
    model: pg2.Generator
    initials: np.ndarray
    fit: np.ndarray
    center: np.ndarray
    macro_std: np.ndarray
    residual_scale: np.ndarray | None


def _fit_generator_full(train: np.ndarray, at_origins: np.ndarray, probe_fit: np.ndarray, macro_dim: int,
                        dt: float, damping: list[float], design: dict) -> FullFit:
    """Exact copy of the frozen PG2 fit, also returning internal train states and transforms."""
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
    Q_chol = I.copy()
    residual_scale = None
    if residual_dim:
        raw = fit[:, macro_dim:]
        residual_scale = np.linalg.cholesky(raw.T @ raw / len(raw) + design["residual_cov_ridge"] * I)
        fit[:, macro_dim:] = solve_triangular(residual_scale, raw.T, lower=True).T
        initials[:, macro_dim:] = solve_triangular(residual_scale, initials[:, macro_dim:].T, lower=True).T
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
    model = pg2.Generator(rho, F, Q_chol, readout, np.sqrt(variance))
    return FullFit(model, initials, fit, center, macro_std, residual_scale)


def _transform(full: FullFit, external: np.ndarray) -> np.ndarray:
    """Map arm-external chart features into the exact internal generator coordinates."""
    values = np.asarray(external, dtype=np.float64) - full.center
    macro = len(full.macro_std)
    values[:, :macro] /= full.macro_std
    if full.residual_scale is not None:
        values[:, macro:] = solve_triangular(full.residual_scale, values[:, macro:].T, lower=True).T
    return values


def _full_A(model: pg2.Generator) -> np.ndarray:
    d = len(model.readout)
    m = len(model.rho)
    A = np.zeros((d, d))
    A[:m, :m] = np.diag(model.rho)
    if d > m:
        A[m:, m:] = model.residual_F
    return A


def _full_L(model: pg2.Generator) -> np.ndarray:
    d = len(model.readout)
    m = len(model.rho)
    L = np.zeros((d, d))
    L[:m, :m] = np.diag(np.sqrt(1.0 - model.rho**2))
    if d > m:
        L[m:, m:] = model.residual_chol
    return L


def _standardize_probe(probes: np.ndarray, train_stop: int, floor: float) -> tuple[np.ndarray, np.ndarray]:
    raw_fit = probes[:train_stop]
    values = probes - raw_fit.mean(axis=0, dtype=np.float64)
    values /= np.maximum(raw_fit.std(axis=0, dtype=np.float64), floor)
    return values, values[:train_stop]


def _reference(window: np.ndarray, stat: dict) -> tuple[np.ndarray, dict]:
    return window, pg2._path_statistics(window[None, :, :], stat)


def _seed(fish_idx: int, slots: int, regime: int, frame: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([20261620, fish_idx, slots, regime, int(frame)])


def _rng(fish_idx: int, slots: int, regime: int, frame: int) -> np.random.Generator:
    return np.random.default_rng(_seed(fish_idx, slots, regime, frame))


def _mean_rollout(model: pg2.Generator, initial: np.ndarray, frames: int) -> np.ndarray:
    A = _full_A(model)
    state = np.asarray(initial, dtype=np.float64).copy()
    path = np.empty((frames, len(model.probe_sd)))
    for t in range(frames):
        state = A @ state
        path[t] = state @ model.readout
    return path


def _innovation_rollout(model: pg2.Generator, initial: np.ndarray, innovations: np.ndarray,
                        measurement: np.ndarray) -> np.ndarray:
    A = _full_A(model)
    draws, frames, d = innovations.shape
    state = np.broadcast_to(initial, (draws, d)).copy()
    paths = np.empty((draws, frames, measurement.shape[-1]))
    for t in range(frames):
        state = state @ A.T + innovations[:, t, :]
        paths[:, t] = state @ model.readout + measurement[:, t, :]
    return paths


def _rollout_reset(model: pg2.Generator, context_internal: np.ndarray, origin: int, frames: int,
                   draws: int, rng: np.random.Generator) -> np.ndarray:
    d = len(model.readout)
    m = len(model.rho)
    A = _full_A(model)
    paths = np.empty((draws, frames, len(model.probe_sd)))
    for t in range(1, frames + 1):
        prior = context_internal[origin + t - 1]
        current = np.broadcast_to(A @ prior, (draws, d)).copy()
        noise = rng.standard_normal((draws, d))
        current[:, :m] += noise[:, :m] * np.sqrt(1.0 - model.rho**2)
        if d > m:
            current[:, m:] += noise[:, m:] @ model.residual_chol.T
        paths[:, t - 1] = current @ model.readout
        paths[:, t - 1] += rng.standard_normal((draws, len(model.probe_sd))) * model.probe_sd
    return paths


def _causal_start(full: FullFit, raw_all: np.ndarray, anchor_all: np.ndarray, origin: int,
                  arm: str, slow: int, dt: float, tau: float) -> np.ndarray:
    d = len(full.model.readout)
    if arm == DIAGONAL:
        external = z1p._causal_ewma_baseline(raw_all[:, :d], dt, tau)[origin]
    else:
        fast = z1p._causal_ewma_baseline(raw_all[:, slow:d], dt, tau)[origin]
        external = np.r_[anchor_all[origin, :slow], fast]
    return _transform(full, external[None, :])[0]


def _backcast_start(full: FullFit, external: np.ndarray, origin: int, A: np.ndarray, lam: float) -> np.ndarray:
    d = A.shape[0]
    z = _transform(full, external[origin:origin + 5, :d])
    normal = lam * np.eye(d)
    rhs = np.zeros(d)
    for k in range(5):
        power = np.linalg.matrix_power(A, k)
        normal += power.T @ power
        rhs += power.T @ z[k]
    return np.linalg.solve(normal, rhs)


def _errors(stats: dict, reference: dict) -> dict[str, float]:
    return {key: float(np.sqrt(np.mean(np.square(stats[key] - reference[key]))))
            for key in ("amplitude", "spatial_cov", "temporal_cov", "acf")}


def _q_stats(e: np.ndarray, L: np.ndarray) -> dict[str, float]:
    Q = L @ L.T
    mean = e.mean(axis=0)
    centered = e - mean
    covariance = centered.T @ centered / len(e)
    return {"mean_max_abs": float(np.max(np.abs(mean))) if e.size else 0.0,
            "cov_max_abs_vs_Q": float(np.max(np.abs(covariance - Q))) if e.size else 0.0,
            "cov_fro_vs_Q": float(np.linalg.norm(covariance - Q)) if e.size else 0.0,
            "Q_max_abs": float(np.max(np.abs(Q)))}


def _innovation_pool(e: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    centered = e - e.mean(axis=0)
    covariance = centered.T @ centered / len(centered)
    first = np.linalg.cholesky(covariance + 1e-12 * np.eye(len(covariance)))
    unit = solve_triangular(first, centered.T, lower=True).T
    unit_cov = unit.T @ unit / len(unit)
    second = np.linalg.cholesky(unit_cov + 1e-12 * np.eye(len(unit_cov)))
    unit = solve_triangular(second, unit.T, lower=True).T
    pool = unit @ L.T
    Q = L @ L.T
    defect = float(np.max(np.abs(pool.T @ pool / len(pool) - Q)))
    return pool, {"pool_max_abs_cov_defect": defect,
                  "pool_max_abs_mean": float(np.max(np.abs(pool.mean(axis=0)))),
                  "Q_max_abs": float(np.max(np.abs(Q)))}


def _sample_innovations(regime: str, pool: np.ndarray, L: np.ndarray, draws: int, frames: int,
                        rng: np.random.Generator, block: int = 9) -> np.ndarray:
    d = pool.shape[1]
    if regime == "gaussian":
        return rng.standard_normal((draws, frames, d)) @ L.T
    if regime == "joint_row_shuffled":
        index = rng.integers(0, len(pool), size=(draws, frames))
        return pool[index]
    if regime == "joint_row_sequential":
        block = min(block, len(pool))
        out = np.empty((draws, frames, d))
        cursor = 0
        while cursor < frames:
            starts = rng.integers(0, len(pool) - block + 1, size=draws)
            for k in range(block):
                if cursor + k >= frames:
                    break
                out[:, cursor + k, :] = pool[starts + k]
            cursor += block
        return out
    raise ValueError(f"Unknown innovation sampler: {regime}")


def _prepare(context: np.ndarray, probes: np.ndarray, fish_idx: int, inherited: dict, proto: dict,
             pg2_proto: dict) -> dict:
    spec = inherited["data"]
    frozen = proto["frozen_inputs"]
    dt = spec["dt_s"]
    fit_stop = spec["fit_frames"][1]
    d_max = frozen["primary_total_slots"]
    slow = frozen["slow_rank"]
    chart = z1p.fit_arm_chart_and_ou(context, "raw_slow_drift", fit_stop, rank=d_max, slow_rank=slow,
                                   dt_s=dt, seed=spec["roi_seed_first_fish"] + fish_idx)
    origins = pg2._origins(spec["eval_frames"], frozen["conditional_frames"], frozen["conditional_origins_per_fish"])
    orig_scores = pg1._project_origins(context, origins, chart, np.ones(d_max))
    anchor = pg2._prefix_anchor(context, chart, int(origins[-1]) + 1, slow, dt, 180.0)
    raw_fit = chart["z_train"]
    anchored_fit = np.c_[anchor[:fit_stop], raw_fit[:, slow:]]
    anchored_starts = np.c_[anchor[origins], orig_scores[:, slow:]]

    probe_std, probe_fit = _standardize_probe(probes, fit_stop, pg2_proto["design"]["scale_floor"])
    stat = pg2_proto["scoring"]
    frames = frozen["conditional_frames"]
    truths = [_reference(probe_std[o + 1:o + 1 + frames], stat) for o in origins]
    n_long = frozen["stationary_frames"]
    eval_start, eval_stop = spec["eval_frames"]
    blocks = [(o, o + n_long) for o in range(eval_start, eval_stop - n_long + 1, n_long)]
    stationary_truths = [_reference(probe_std[a:b], stat) for a, b in blocks]

    all_frames = np.arange(len(context))
    raw_all = pg1._project_origins(context, all_frames, chart, np.ones(d_max))
    anchor_all = pg2._prefix_anchor(context, chart, len(context), slow, dt, 180.0)
    anchored_all = np.c_[anchor_all, raw_all[:, slow:]]
    return {"chart": chart, "origins": origins, "orig_scores": orig_scores, "anchor": anchor,
            "raw_fit": raw_fit, "anchored_fit": anchored_fit, "anchored_starts": anchored_starts,
            "probe_std": probe_std, "probe_fit": probe_fit, "stat": stat, "truths": truths,
            "stationary_truths": stationary_truths, "blocks": blocks,
            "raw_all": raw_all, "anchor_all": anchor_all, "anchored_all": anchored_all,
            "dt": dt, "fit_stop": fit_stop, "slow": slow, "d_max": d_max}


def _fit_arms(prepared: dict, d: int, residual: int, dt: float, damping: list[float],
              design: dict) -> dict[str, tuple[FullFit, np.ndarray, pg2.Generator]]:
    raw_fit, anchored_fit = prepared["raw_fit"], prepared["anchored_fit"]
    orig_scores, anchored_starts, probe_fit = prepared["orig_scores"], prepared["anchored_starts"], prepared["probe_fit"]
    diagonal = _fit_generator_full(raw_fit[:, :d], orig_scores[:, :d], probe_fit, d, dt, damping, design)
    slow_fast = _fit_generator_full(anchored_fit[:, :d], anchored_starts[:, :d], probe_fit, d, dt, damping, design)
    colored = _fit_generator_full(anchored_fit[:, :d], anchored_starts[:, :d], probe_fit, d - residual,
                                  dt, damping, design)
    pg_diagonal = pg2._fit_generator(raw_fit[:, :d], orig_scores[:, :d], probe_fit, d, dt, damping, design)
    pg_slow_fast = pg2._fit_generator(anchored_fit[:, :d], anchored_starts[:, :d], probe_fit, d, dt, damping, design)
    pg_colored = pg2._fit_generator(anchored_fit[:, :d], anchored_starts[:, :d], probe_fit, d - residual,
                                    dt, damping, design)
    for label, full, frozen in (("diagonal", diagonal, pg_diagonal), ("slow_fast", slow_fast, pg_slow_fast),
                                 ("colored", colored, pg_colored)):
        for ours, theirs, name in ((full.model.rho, frozen[0].rho, "rho"),
                                    (full.model.residual_F, frozen[0].residual_F, "F"),
                                    (full.model.residual_chol, frozen[0].residual_chol, "Q_chol"),
                                    (full.model.readout, frozen[0].readout, "readout"),
                                    (full.model.probe_sd, frozen[0].probe_sd, "probe_sd"),
                                    (full.initials, frozen[1], "initials")):
            if not np.allclose(ours, theirs, rtol=0.0, atol=1e-14):
                raise ValueError(f"Internal full fit diverged from frozen PG2 fit: {label}/{name}")
    white = pg2._white_control(colored.model)
    return {
        DIAGONAL: (diagonal, orig_scores[:, :d], pg_diagonal[0]),
        SLOW_FAST: (slow_fast, anchored_starts[:, :d], pg_slow_fast[0]),
        COLORED: (colored, colored.initials, pg_colored[0]),
        WHITE: (colored, colored.initials, white),
    }


def _d1_oracle(full: FullFit, model: pg2.Generator, external: np.ndarray, origins: np.ndarray,
               truths: list, fish_idx: int, slots: int, stat: dict, draws: int, frames: int) -> dict:
    windows = []
    noiseless = []
    for origin, (truth, reference) in zip(origins, truths, strict=True):
        latent = _transform(full, external[origin + 1:origin + 1 + frames, :len(model.readout)])
        mean = latent @ model.readout
        noise = _rng(fish_idx, slots, 100, int(origin)).standard_normal((draws, frames, mean.shape[1]))
        noise *= model.probe_sd
        paths = mean[None, :, :] + noise
        windows.append(pg2._score(pg2._ensemble(paths, stat), truth, reference))
        stats = pg2._path_statistics(mean[None, :, :], stat)
        noiseless.append({**_errors(stats, reference),
                          "psd_tv": float(0.5 * np.abs(stats["psd"] - reference["psd"]).sum(axis=0).mean()),
                          "tail_rate": float(stats["tail"]), "reference_tail_rate": float(reference["tail"])})
    return {"conditional": pg2._window_summary(windows),
            "noiseless_mean": {key: float(np.mean([row[key] for row in noiseless])) for key in noiseless[0]},
            "noiseless_windows": noiseless,
            "status": "OBS-oracle reconstruction floor; uses future context, not deployable, not promoted"}


def _d2_initial(full: FullFit, model: pg2.Generator, starts: np.ndarray, raw_all: np.ndarray,
                anchor_all: np.ndarray, external: np.ndarray, origins: np.ndarray, truths: list,
                probe_std: np.ndarray, fish_idx: int, slots: int, stat: dict, draws: int, frames: int,
                dt: float, slow: int, arm: str) -> dict:
    causal = []
    baseline_matched = []
    backcast = []
    A = _full_A(model)
    for index, (origin, (truth, reference)) in enumerate(zip(origins, truths, strict=True)):
        from_causal = _causal_start(full, raw_all, anchor_all, int(origin), arm, slow, dt, 2.0)
        paths = pg2._rollout(model, from_causal, frames, draws, _rng(fish_idx, slots, 0, int(origin)))
        causal.append(pg2._score(pg2._ensemble(paths, stat), truth, reference))

        truth_slice = probe_std[origin + 5:origin + 56]
        reference_slice = pg2._path_statistics(truth_slice[None, :, :], stat)
        base_paths = pg2._rollout(model, starts[index], frames, draws, _rng(fish_idx, slots, 0, int(origin)))
        z0 = _backcast_start(full, external, int(origin), A, 1e-3)
        bc_paths = pg2._rollout(model, z0, frames, draws, _rng(fish_idx, slots, 0, int(origin)))
        baseline_matched.append(pg2._score(pg2._ensemble(base_paths[:, 4:, :], stat), truth_slice, reference_slice))
        backcast.append(pg2._score(pg2._ensemble(bc_paths[:, 4:, :], stat), truth_slice, reference_slice))
    return {"causal_assimilation": {**pg2._window_summary(causal),
                                      "status": "causal initial-state-only diagnostic; not promoted"},
            "backcast_matching_window": {
                "start_offset_s": 2.0, "frames": frames - 4, "status": STATUS_NONCAUSAL,
                "baseline": pg2._window_summary(baseline_matched),
                "backcast": pg2._window_summary(backcast)}}


def _d3_prior_reset(full: FullFit, model: pg2.Generator, starts: np.ndarray, external: np.ndarray,
                    origins: np.ndarray, truths: list, probe_std: np.ndarray, fish_idx: int, slots: int,
                    stat: dict, draws: int, frames: int) -> dict:
    d = len(model.readout)
    context_internal = _transform(full, external[:, :d])
    A = _full_A(model)
    L = _full_L(model)
    reset = []
    realized = []
    decomposition = []
    for index, (origin, (truth, reference)) in enumerate(zip(origins, truths, strict=True)):
        paths = _rollout_reset(model, context_internal, int(origin), frames, draws,
                               _rng(fish_idx, slots, 200, int(origin)))
        reset.append(pg2._score(pg2._ensemble(paths, stat), truth, reference))
        realized.append(context_internal[origin + 1:origin + 1 + frames] - context_internal[origin:origin + frames] @ A.T)
        open_mean = _mean_rollout(model, starts[index], frames)
        oracle_mean = context_internal[origin + 1:origin + 1 + frames] @ model.readout
        truth_path = probe_std[origin + 1:origin + 1 + frames]
        propagation = open_mean - oracle_mean
        reconstruction = oracle_mean - truth_path
        mse = float(np.mean(np.square(open_mean - truth_path)))
        prop = float(np.mean(np.square(propagation)))
        recon = float(np.mean(np.square(reconstruction)))
        cross = float(2.0 * np.mean(propagation * reconstruction))
        decomposition.append({"mse": mse, "propagation": prop, "reconstruction": recon, "cross": cross,
                              "identity_defect": float(abs(mse - (prop + recon + cross)))})
    quality = _q_stats(np.concatenate(realized, axis=0), L)
    return {"reset": {**pg2._window_summary(reset),
                      "status": "per-frame prior context reset; uses future context, not promoted"},
            "realized_innovation": {**quality,
                                    "note": "context-chart realized change; contains reconstruction error, not process innovation"},
            "decomposition": {
                "mean": {key: float(np.mean([row[key] for row in decomposition])) for key in decomposition[0]},
                "max_identity_defect": float(max(row["identity_defect"] for row in decomposition)),
                "windows": decomposition,
                "note": "MSE = propagation + reconstruction + cross on deterministic probe means; cross reported separately, not an additive error share"}}


def _d4_innovation(full: FullFit, model: pg2.Generator, starts: np.ndarray, origins: np.ndarray,
                   truths: list, stationary_truths: list, fish_idx: int, slots: int, stat: dict,
                   draws: int, frames: int, stationary_frames: int, include_stationary: bool) -> dict:
    A = _full_A(model)
    L = _full_L(model)
    Q = L @ L.T
    innovations = full.fit[1:] - full.fit[:-1] @ A.T
    pool, quality = _innovation_pool(innovations, L)
    regimes = ("gaussian", "joint_row_shuffled", "joint_row_sequential")
    seeds = {"gaussian": 300, "joint_row_shuffled": 301, "joint_row_sequential": 302}
    conditional = {name: [] for name in regimes}
    sampler_cov = {name: [] for name in regimes}
    for index, (origin, (truth, reference)) in enumerate(zip(origins, truths, strict=True)):
        measurement = _rng(fish_idx, slots, 350, int(origin)).standard_normal(
            (draws, frames, len(model.probe_sd))) * model.probe_sd
        for name in regimes:
            innovation = _sample_innovations(name, pool, L, draws, frames,
                                             _rng(fish_idx, slots, seeds[name], int(origin)))
            flat = innovation.reshape(-1, len(model.readout))
            sampler_cov[name].append(float(np.max(np.abs(flat.T @ flat / len(flat) - Q))))
            paths = _innovation_rollout(model, starts[index], innovation, measurement)
            conditional[name].append(pg2._score(pg2._ensemble(paths, stat), truth, reference))
    payload = {
        "status": "train-only proxy-innovation shape diagnostic; Q, initial state, A, H and slots fixed; not promoted",
        "q_matching": {**quality, "sampler_ensemble_cov_max_abs": {name: float(max(sampler_cov[name])) for name in regimes}},
        "regimes": {name: pg2._window_summary(conditional[name]) for name in regimes},
    }
    if include_stationary:
        initial = _rng(fish_idx, slots, 400, 0).standard_normal((draws, len(model.readout)))
        measurement = _rng(fish_idx, slots, 350, 0).standard_normal(
            (draws, stationary_frames, len(model.probe_sd))) * model.probe_sd
        station = {}
        for name in regimes:
            innovation = _sample_innovations(name, pool, L, draws, stationary_frames,
                                             _rng(fish_idx, slots, 400 + seeds[name], 0))
            paths = _innovation_rollout(model, initial, innovation, measurement)
            ensemble = pg2._ensemble(paths, stat)
            windows = [pg2._score(ensemble, truth, reference) for truth, reference in stationary_truths]
            station[name] = pg2._window_summary(windows)
        payload["stationary"] = station
    return payload


def _fraction_change(candidate: float, baseline: float) -> float | None:
    if not np.isfinite(baseline) or baseline == 0.0:
        return None
    value = float((baseline - candidate) / baseline)
    return value if np.isfinite(value) else None


def _compare_windows(candidate: dict, baseline: dict, metrics: tuple[str, ...] = METRICS) -> dict:
    rows = []
    for cand, base in zip(candidate["windows"], baseline["windows"], strict=True):
        rows.append({key: _fraction_change(cand[key], base[key]) for key in metrics})
    return {"mean_fraction_improvement": {key: _fraction_change(candidate["mean"][key], baseline["mean"][key])
                                          for key in metrics},
            "windows": rows}


def _numeric_slots(model: pg2.Generator, arm: str, d: int, residual: int, slow: int) -> dict:
    if arm == DIAGONAL:
        return {"total": d, "slow": 0, "fast": d, "residual": 0, "added_slots": 0}
    if arm == SLOW_FAST:
        return {"total": d, "slow": slow, "fast": d - slow, "residual": 0, "added_slots": 0}
    return {"total": d, "slow": slow, "fast": d - slow - residual, "residual": residual, "added_slots": 0}


def _parity_report(fish: dict, frozen: dict, tolerance: float) -> dict:
    report = {}
    passed = True
    for fid, entry in fish.items():
        report[fid] = {}
        for budget, rows in entry["budgets"].items():
            report[fid][budget] = {}
            for arm, row in rows["baseline"].items():
                frozen_row = frozen["fish"][fid]["budgets"][budget][arm]
                checks = {}
                for regime in ("conditional", "stationary"):
                    ours = row[regime]
                    theirs = frozen_row[regime]
                    max_abs = 0.0
                    for index, (left, right) in enumerate(zip(ours["windows"], theirs["windows"], strict=True)):
                        if set(left) != set(right):
                            raise ValueError("PG2 baseline window schema changed")
                        for key in left:
                            max_abs = max(max_abs, abs(left[key] - right[key]))
                    mean_abs = max(abs(ours["mean"][key] - theirs["mean"][key]) for key in ours["mean"])
                    checks[regime] = {"max_abs_window": float(max_abs), "max_abs_mean": float(mean_abs),
                                      "pass": bool(max_abs <= tolerance and mean_abs <= tolerance)}
                    passed = passed and checks[regime]["pass"]
                report[fid][budget][arm] = checks
    return {"pass": bool(passed), "tolerance": tolerance, "by_fish_budget_arm": report}


def _family_summary(fish: dict) -> dict:
    def value(fid: str, budget: str, arm: str, group: str, *path) -> float:
        budget_row = fish[fid]["budgets"][budget]
        node = budget_row["baseline"][arm] if group == "baseline" else budget_row["diagnostics"][group][arm]
        for key in path:
            node = node[key]
        return float(node)

    summary = {"d1_obs_oracle": {}, "d2_initial_state": {}, "d3_prior_reset": {}, "d4_innovation_shape": {}}
    for fid in fish:
        summary["d1_obs_oracle"][fid] = {}
        summary["d2_initial_state"][fid] = {}
        summary["d3_prior_reset"][fid] = {}
        summary["d4_innovation_shape"][fid] = {}
        for budget in fish[fid]["budgets"]:
            summary["d1_obs_oracle"][fid][budget] = {}
            summary["d2_initial_state"][fid][budget] = {}
            summary["d3_prior_reset"][fid][budget] = {}
            summary["d4_innovation_shape"][fid][budget] = {}
            for arm in ARMS:
                baseline = value(fid, budget, arm, "baseline", "conditional", "mean", "path_es")
                d1 = value(fid, budget, arm, "d1_obs_oracle", "conditional", "mean", "path_es")
                summary["d1_obs_oracle"][fid][budget][arm] = {
                    "baseline_path_es": baseline, "oracle_path_es": d1,
                    "fraction_improvement": _fraction_change(d1, baseline)}
                causal = value(fid, budget, arm, "d2_initial_state", "causal_assimilation", "mean", "path_es")
                back = value(fid, budget, arm, "d2_initial_state", "backcast_matching_window", "backcast", "mean", "path_es")
                base_match = value(fid, budget, arm, "d2_initial_state", "backcast_matching_window", "baseline", "mean", "path_es")
                summary["d2_initial_state"][fid][budget][arm] = {
                    "causal_fraction_improvement": _fraction_change(causal, baseline),
                    "backcast_fraction_improvement_vs_matched_baseline": _fraction_change(back, base_match),
                    "causal_status": "causal diagnostic", "backcast_status": STATUS_NONCAUSAL}
                reset = value(fid, budget, arm, "d3_prior_reset", "reset", "mean", "path_es")
                summary["d3_prior_reset"][fid][budget][arm] = {
                    "reset_fraction_improvement": _fraction_change(reset, baseline),
                    "reset_status": "non-causal reference; not promoted"}
                if arm in D4_ARMS:
                    d4 = fish[fid]["budgets"][budget]["diagnostics"]["d4_innovation_shape"][arm]["regimes"]
                    gaussian = float(d4["gaussian"]["mean"]["path_es"])
                    summary["d4_innovation_shape"][fid][budget][arm] = {
                        name: {"path_es_fraction_improvement_vs_gaussian": _fraction_change(float(d4[name]["mean"]["path_es"]), gaussian),
                               "temporal_cov_fraction_improvement_vs_gaussian": _fraction_change(
                                   float(d4[name]["mean"]["temporal_cov"]), float(d4["gaussian"]["mean"]["temporal_cov"]))}
                        for name in ("joint_row_shuffled", "joint_row_sequential")}
    return summary


def _finite_clean(value, path: str = "report", issues: list[str] | None = None):
    """Replace non-finite report floats with null and record their paths."""
    if issues is None:
        issues = []
    if isinstance(value, dict):
        return {key: _finite_clean(item, f"{path}.{key}", issues) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _finite_clean(value.tolist(), path, issues)
    if isinstance(value, (list, tuple)):
        return [_finite_clean(item, f"{path}[{index}]", issues) for index, item in enumerate(value)]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        issues.append(path)
        return None
    return value


def _acceptance(fish: dict, frozen: dict, parity: dict, proto: dict) -> dict:
    primary = str(proto["frozen_inputs"]["primary_total_slots"])
    signals = []
    mixed = []
    for arm in D4_ARMS:
        per_fish = []
        for fid in fish:
            budget_row = fish[fid]["budgets"][primary]
            row = budget_row["diagnostics"]["d4_innovation_shape"][arm]["regimes"]
            gaussian = float(row["gaussian"]["mean"]["path_es"])
            gains = [_fraction_change(float(row[name]["mean"]["path_es"]), gaussian)
                     for name in ("joint_row_shuffled", "joint_row_sequential")]
            per_fish.append(max(gains))
        if all(gain >= 0.01 for gain in per_fish):
            signals.append({"arm": arm, "fraction_improvement": per_fish})
        if min(per_fish) < 0 < max(per_fish):
            mixed.append({"arm": arm, "fraction_improvement": per_fish})
    return {
        "promotion": False,
        "original_pg2_acceptance_unchanged": True,
        "original_pg2_acceptance": frozen["acceptance"],
        "noncausal_references_not_promoted": ["d1_obs_oracle", "d2_noncausal_backcast", "d3_per_frame_prior_reset"],
        "fixed_slots": True,
        "added_stochastic_slots": 0,
        "fast_state_slots_unchanged": True,
        "baseline_parity": parity["pass"],
        "innovation_shape_signal_at_64_vs_gaussian": signals,
        "mixed_evidence": bool(mixed),
        "unique_root_cause": None,
        "interpretation": "Diagnostic only. No promotion and no unique root-cause claim; mixed evidence is retained as mixed."
    }


def _run_budget(prepared: dict, arms: dict, d: int, residual: int, fish_idx: int, slots: int,
                proto: dict, pg2_proto: dict) -> dict:
    frozen = proto["frozen_inputs"]
    draws = frozen["draws"]
    frames = frozen["conditional_frames"]
    stationary_frames = frozen["stationary_frames"]
    stat = prepared["stat"]
    origins = prepared["origins"]
    truths = prepared["truths"]
    stationary_truths = prepared["stationary_truths"]
    probe_std = prepared["probe_std"]
    dt = prepared["dt"]
    slow = prepared["slow"]
    raw_all, anchor_all, anchored_all = prepared["raw_all"], prepared["anchor_all"], prepared["anchored_all"]

    baseline = {}
    for arm in ARMS:
        full, starts, model = arms[arm]
        conditional, stationary = pg2._score_model(model, starts, truths, stationary_truths, origins, fish_idx, pg2_proto)
        baseline[arm] = {"conditional": conditional, "stationary": stationary,
                         "numeric": pg2._numeric(model, prepared["chart"]["V"][:, :d], arm, pg2_proto),
                         "slot_accounting": _numeric_slots(model, arm, d, residual, slow)}

    diagnostics = {"d1_obs_oracle": {}, "d2_initial_state": {}, "d3_prior_reset": {}, "d4_innovation_shape": {}}
    for arm in ARMS:
        full, starts, model = arms[arm]
        external = raw_all[:, :d] if arm == DIAGONAL else anchored_all[:, :d]
        diagnostics["d1_obs_oracle"][arm] = _d1_oracle(full, model, external, origins, truths, fish_idx, slots, stat,
                                                       draws, frames)
        diagnostics["d2_initial_state"][arm] = _d2_initial(full, model, starts, raw_all[:, :d], anchor_all,
                                                           external, origins, truths, probe_std, fish_idx, slots,
                                                           stat, draws, frames, dt, slow, arm)
        diagnostics["d3_prior_reset"][arm] = _d3_prior_reset(full, model, starts, external, origins, truths,
                                                             probe_std, fish_idx, slots, stat, draws, frames)
        if arm in D4_ARMS:
            diagnostics["d4_innovation_shape"][arm] = _d4_innovation(
                full, model, starts, origins, truths, stationary_truths, fish_idx, slots, stat,
                draws, frames, stationary_frames, include_stationary=(d == 64 and arm in (DIAGONAL, SLOW_FAST)))

    white_colored = []
    for key in ("amplitude", "spatial_cov", "temporal_cov", "acf", "path_es", "psd_tv", "tail_rate"):
        white_colored.append(abs(diagnostics["d1_obs_oracle"][WHITE]["conditional"]["mean"][key]
                                 - diagnostics["d1_obs_oracle"][COLORED]["conditional"]["mean"][key]))
    diagnostics["d1_obs_oracle"]["white_colored_max_abs_difference"] = float(max(white_colored))

    comparisons = {}
    for arm in ARMS:
        comparisons[arm] = {
            "d1_obs_oracle_vs_baseline": _compare_windows(diagnostics["d1_obs_oracle"][arm]["conditional"], baseline[arm]["conditional"]),
            "d2_causal_vs_baseline": _compare_windows(diagnostics["d2_initial_state"][arm]["causal_assimilation"], baseline[arm]["conditional"]),
            "d2_backcast_vs_matched_baseline": _compare_windows(
                diagnostics["d2_initial_state"][arm]["backcast_matching_window"]["backcast"],
                diagnostics["d2_initial_state"][arm]["backcast_matching_window"]["baseline"]),
            "d3_reset_vs_baseline": _compare_windows(diagnostics["d3_prior_reset"][arm]["reset"], baseline[arm]["conditional"]),
        }
        if arm in D4_ARMS:
            d4 = diagnostics["d4_innovation_shape"][arm]["regimes"]
            comparisons[arm]["d4_shuffled_vs_gaussian"] = _compare_windows(d4["joint_row_shuffled"], d4["gaussian"])
            comparisons[arm]["d4_sequential_vs_gaussian"] = _compare_windows(d4["joint_row_sequential"], d4["gaussian"])
    return {"baseline": baseline, "diagnostics": diagnostics, "comparisons": comparisons,
            "slot_accounting": _numeric_slots(arms[SLOW_FAST][2], SLOW_FAST, d, residual, slow)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Verified Z1-P two-fish development cache")
    args = parser.parse_args()
    proto = _load_protocol()
    lock = _load_execution_lock()
    _verify_execution_lock(lock)
    pg2_proto, inherited = _verify_frozen(proto)
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked PG2-D result: {OUTPUT.name}")
    frozen = _load_checked(PG2_RESULTS, PG2_RESULTS_SHA256, "Frozen PG2 results")
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    fish = {}
    for fish_idx, fid in enumerate(pg1.DEVELOPMENT_FISH):
        context, probes, provenance = pg1._read_development_fish(args.cache, inherited["data"], fish_idx)
        prepared = _prepare(context, probes, fish_idx, inherited, proto, pg2_proto)
        budgets = {}
        for d in (proto["frozen_inputs"]["primary_total_slots"], *proto["frozen_inputs"]["sensitivity_total_slots"]):
            residual = pg2_proto["design"]["residual_rank_by_total"][str(d)]
            arms = _fit_arms(prepared, d, residual, prepared["dt"], inherited["fit"]["damping_rates_per_s"],
                             pg2_proto["design"])
            budgets[str(d)] = _run_budget(prepared, arms, d, residual, fish_idx, d, proto, pg2_proto)
        fish[fid] = {**provenance, "conditional_origins": prepared["origins"].tolist(),
                     "stationary_eval_blocks": prepared["blocks"], "budgets": budgets}
    parity = _parity_report(fish, frozen, proto["parity"]["abs_tolerance"])
    summary = _family_summary(fish)
    acceptance = _acceptance(fish, frozen, parity, proto)
    helper = Path(z1p.__file__).resolve()
    sources = (Path(__file__).resolve(), Path(pg1.__file__).resolve(), Path(pg2.__file__).resolve(), helper,
               helper.with_name("z1_dimension_scan.py"), helper.with_name("z1_calcium_models.py"))
    report = {
        "schema": "magi_hg.pg2_d.results.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "execution_lock_sha256": _sha256(EXECUTION_LOCK),
        "frozen_inputs": proto["frozen_inputs"],
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "runtime": {"python": platform.python_version(),
                    **{name: version(name) for name in ("numpy", "scipy", "h5py", "hdf5plugin")}},
        "started_at_utc": started_at,
        "elapsed_s": time.monotonic() - started,
        "parity": parity,
        "fish": fish,
        "summary": summary,
        "acceptance": acceptance,
    }
    report["nonfinite_values"] = []
    safe = _finite_clean(report, "report", report["nonfinite_values"])
    encoded = json.dumps(safe, indent=2, allow_nan=False) + "\n"
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(encoded)
    print(f"[PG2-D] wrote {OUTPUT.relative_to(ROOT)} ({report['elapsed_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
