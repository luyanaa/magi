"""Z1.4–5 on released ZAPBench fluorescence; development-only, taxis sealed.

All arms use the same training chart and observation noise, and assimilate the
same non-probe channels. Only train moments fit models; the shared optical pole
is picked on validation open-loop risk. Test outages remove existing actual
measurements, not biological stimulation. Spatial slabs are not atlas ROIs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder.zebrafish_observation_filter import update_latent_blocks  # noqa: E402

if __package__:
    from . import zapbench_z1_data as data
    from .z1_calcium_models import DECAY_GRID_S, MOMENT_LAGS, TAU_GRID_S, Model, _discrete, fit_models
    from .z1_dimension_scan import _basis
else:
    import zapbench_z1_data as data
    from z1_calcium_models import DECAY_GRID_S, MOMENT_LAGS, TAU_GRID_S, Model, _discrete, fit_models
    from z1_dimension_scan import _basis

N_CELLS, RANK = 4096, 64
WARM, DROP, RESTORE = 16, 12, 20
WINDOW = WARM + DROP + RESTORE
RECOVERY_RMS = 0.10
RECOVERY_STREAK = 3
PROBE_STRIDE = 8
SEGMENTATION_SHA256 = "ef8940e36096d076bec97611366bcf55e73f6db7965f1ad97453be56d252d88a"
SCENARIOS = ("control", "slab", "dispersed", "global")
UNIT_NOISE = np.ones(RANK)
ALL_ACTIVE = np.ones(RANK, dtype=bool)


@dataclass(frozen=True)
class Projection:
    """Exact noise-whitened QR reduction of a fixed observation subset."""
    cells: np.ndarray
    inverse_sd: np.ndarray
    orthogonal: np.ndarray
    loading: np.ndarray

    def reduce(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        white = y[:, self.cells] * self.inverse_sd
        compact = white @ self.orthogonal
        # Orthogonal noise contains no state information but contributes to NIS.
        outside = np.einsum("tc,tc->t", white, white) - np.einsum("td,td->t", compact, compact)
        return compact, np.maximum(outside, 0), len(self.cells)


@dataclass(frozen=True)
class Window:
    condition: str
    first_frame: int
    target: np.ndarray
    observations: dict[str, tuple[np.ndarray, np.ndarray, int]]


@dataclass(frozen=True)
class PathResult:
    prior: np.ndarray
    posterior: np.ndarray
    nis_per_sensor: np.ndarray


def _soma_x(segmentation: Path, ids: np.ndarray) -> np.ndarray:
    raw = segmentation.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SEGMENTATION_SHA256:
        raise ValueError("Segmentation does not match the pinned 20240930 public object")
    table = json.loads(raw)
    # The official loader sorts by label. A trace column f is label f+1;
    # dataframe row keys are not a substitute for labels.
    by_label = {int(label): key for key, label in table["label"].items()}
    if sorted(by_label) != list(range(1, data.TRACE_SHAPE[1] + 1)):
        raise ValueError("Soma labels cannot be joined one-to-one to trace columns")
    x = np.array([table["centroid_x"][by_label[int(f) + 1]] for f in ids])
    if x.shape != (N_CELLS,) or not np.all(np.isfinite(x) & (x >= 0) & (x < 2048)):
        raise ValueError("Invalid soma coordinates in released x axis")
    return x


def _masks(x: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    lower = x < np.median(x)
    sides = {"lower_x": lower, "upper_x": ~lower}
    rng = np.random.default_rng(data.SEED)
    probe = np.zeros(len(x), dtype=bool)
    for side in sides.values():
        idx = np.flatnonzero(side)
        probe[rng.permutation(idx)[:len(idx) // PROBE_STRIDE]] = True
    keep = ~probe
    masks = {"control": keep}
    for name, side in sides.items():
        masks[f"slab_{name}"] = keep & ~side
        dispersed = keep.copy()
        dispersed[rng.permutation(np.flatnonzero(keep))[:np.count_nonzero(keep & side)]] = False
        masks[f"dispersed_{name}"] = dispersed
    return masks, {name: side[probe] for name, side in sides.items()}, probe


def _projection(V: np.ndarray, r: np.ndarray, mask: np.ndarray) -> Projection:
    cells = np.flatnonzero(mask)
    inv_sd = 1 / np.sqrt(r[cells])
    if len(cells) < V.shape[1]:
        raise ValueError("Observation block too small for the locked modal chart")
    U, B = np.linalg.qr(inv_sd[:, None] * V[cells], mode="reduced")
    return Projection(cells, inv_sd, U, B)


def _fit_chart(records: list[data.DevelopmentCondition]):
    y = np.concatenate([rec.train for rec in records], dtype=np.float64)
    center = y.mean(axis=0)
    scale = np.maximum(y.std(axis=0), 1e-6)
    y -= center
    y /= scale
    V = _basis(y, RANK, np.random.default_rng(data.SEED + N_CELLS))
    z = y @ V
    for start in range(0, len(y), 256):
        y[start:start + 256] -= z[start:start + 256] @ V.T
    r = np.maximum(np.einsum("tc,tc->c", y, y) / len(y), 1e-4)
    return center, scale, V, r, np.split(z, np.cumsum([len(rec.train) for rec in records[:-1]]))


def _windows(records, manifest_rows, split, projections, probe, center, scale) -> list[Window]:
    windows = []
    steps = WARM if split == "validation" else WINDOW
    for rec, row in zip(records, manifest_rows, strict=True):
        source = getattr(rec, split)
        if len(source) < WINDOW:
            raise ValueError(f"{rec.name}/{split} has no complete locked window")
        for offset in range(0, len(source) - WINDOW + 1, WINDOW):
            y = (source[offset:offset + WINDOW] - center) / scale
            windows.append(Window(rec.name, row[split][0] + offset, y[:, probe],
                                  {key: p.reduce(y[:steps] if key == "control" else y[WARM:WARM + DROP])
                                   for key, p in projections.items()}))
    return windows


def _emissions(model: Model, projections: dict[str, Projection]) -> dict[str, np.ndarray]:
    d, m = RANK, model.transition.shape[0]
    emissions = {}
    for name, p in projections.items():
        H = np.zeros((d, m))
        H[:, model.emission_slice] = p.loading
        emissions[name] = H
    return emissions


def _advance(model: Model, emissions: dict[str, np.ndarray], window: Window,
             mean: np.ndarray, P: np.ndarray, key: str, t: int):
    A = model.transition
    prior = A @ mean
    P = A @ P @ A.T + model.innovation
    if key == "global":
        return prior, prior, P, np.nan
    z, outside, n = window.observations[key]
    i = t if key == "control" else t - WARM
    mean, P, nis, _ = update_latent_blocks(prior, P, [(emissions[key], z[i], UNIT_NOISE, ALL_ACTIVE)])
    # NIS includes the discarded orthogonal noise and uses the original count.
    return prior, mean, P, (nis + outside[i]) / n


def _warm(model: Model, emissions: dict[str, np.ndarray], window: Window) -> tuple[np.ndarray, np.ndarray]:
    mean, P = np.zeros(len(model.transition)), model.stationary
    for t in range(WARM):
        _, mean, P, _ = _advance(model, emissions, window, mean, P, "control", t)
    return mean, P


def _roll(model: Model, emissions: dict[str, np.ndarray], window: Window,
          outage: str, init: tuple[np.ndarray, np.ndarray]) -> PathResult:
    mean, P = init
    prior = np.empty((DROP + RESTORE, RANK))
    post = np.empty_like(prior)
    nis = np.empty(DROP + RESTORE)
    for t in range(WARM, WINDOW):
        key = outage if t < WARM + DROP else "control"
        predicted, mean, P, nis[t - WARM] = _advance(model, emissions, window, mean, P, key, t)
        prior[t - WARM] = predicted[model.emission_slice]
        post[t - WARM] = mean[model.emission_slice]
    return PathResult(prior, post, nis)


def _forecast_maps(model: Model, readout: np.ndarray) -> list[np.ndarray]:
    return [readout @ np.linalg.matrix_power(model.transition, h)[model.emission_slice]
            for h in data.HORIZON_FRAMES]


def _forecast(maps: list[np.ndarray], mean: np.ndarray, target: np.ndarray) -> list[float]:
    return [float(np.mean((M @ mean - target[WARM - 1 + h]) ** 2))
            for M, h in zip(maps, data.HORIZON_FRAMES)]


def _recover(delta_rms: np.ndarray) -> int | None:
    within = delta_rms <= RECOVERY_RMS
    sustained = np.flatnonzero(np.convolve(within.astype(int), np.ones(RECOVERY_STREAK, dtype=int), "valid")
                               == RECOVERY_STREAK)
    return int(sustained[0]) if len(sustained) else None


def _row(path: PathResult, control: PathResult, window: Window, readout: np.ndarray,
         side: np.ndarray, scenario: str, name: str) -> dict:
    V, target = readout[side], window.target[WARM:, side]
    pred, post = path.prior @ V.T, path.posterior @ V.T
    before, after = np.mean((pred - target) ** 2, axis=1), np.mean((post - target) ** 2, axis=1)
    ref = control.posterior @ V.T
    excess = after - np.mean((ref - target) ** 2, axis=1)
    recover = None if scenario == "control" else _recover(np.sqrt(np.mean((post[DROP:] - ref[DROP:]) ** 2, axis=1)))
    return {"condition": window.condition, "window_first_frame": window.first_frame,
            "region": name, "scenario": scenario, "recovery_frame": recover,
            "outage_prior_mse": float(before[:DROP].mean()), "outage_post_mse": float(after[:DROP].mean()),
            "restored_prior_mse": float(before[DROP:].mean()), "restored_post_mse": float(after[DROP:].mean()),
            "outage_excess_post_mse_vs_control": float(excess[:DROP].mean()),
            "first_restored_prior_mse": float(before[DROP]),
            "outage_nis_per_observed_cell": None if scenario == "global" else float(path.nis_per_sensor[:DROP].mean()),
            "restored_nis_per_observed_cell": float(path.nis_per_sensor[DROP:].mean())}


def _condition_means(rows: list[dict], key: str) -> dict[str, np.ndarray]:
    return {c: np.mean([r[key] for r in rows if r["condition"] == c], axis=0)
            for c in dict.fromkeys(r["condition"] for r in rows)}


def _balanced(rows: list[dict], key: str) -> np.ndarray:
    return np.mean(list(_condition_means(rows, key).values()), axis=0)


def _validate_models(models, windows, projections, readout) -> list[dict]:
    out = []
    for model in models:
        Hs = _emissions(model, projections)
        maps = _forecast_maps(model, readout)
        forecasts = []
        for w in windows:
            mean, _ = _warm(model, Hs, w)
            forecasts.append({"condition": w.condition, "mse": _forecast(maps, mean, w.target)})
        risks = _balanced(forecasts, "mse")
        out.append({"model": model.name, "tau_s": model.shared_tau_s, "lead_mse": risks.tolist(),
                    "selection_risk": float(risks.mean())})
    return out


def _evaluate(model, windows, projections, readout, sides) -> dict:
    Hs = _emissions(model, projections)
    maps = _forecast_maps(model, readout)
    forecasts, rows = [], []
    for w in windows:
        warm = _warm(model, Hs, w)
        base = _roll(model, Hs, w, "control", warm)
        forecasts.append({"condition": w.condition, "mse": _forecast(maps, warm[0], w.target)})
        global_outage = _roll(model, Hs, w, "global", warm)
        np.testing.assert_array_equal(global_outage.prior[:DROP], global_outage.posterior[:DROP])
        for name, side in sides.items():
            for scenario in SCENARIOS:
                if scenario == "control":
                    path = base
                elif scenario == "global":
                    path = global_outage
                else:
                    path = _roll(model, Hs, w, f"{scenario}_{name}", warm)
                rows.append(_row(path, base, w, readout, side, scenario, name))

    summaries = {}
    for scenario in SCENARIOS:
        subset = [r for r in rows if r["scenario"] == scenario]
        rms = {k.replace("_mse", "_rmse"): float(np.sqrt(_balanced(subset, k))) for k in (
            "outage_prior_mse", "outage_post_mse", "restored_prior_mse", "restored_post_mse", "first_restored_prior_mse")}
        recover = [r["recovery_frame"] for r in subset if r["recovery_frame"] is not None]
        summaries[scenario] = {**rms, "outage_excess_mse_vs_control": float(_balanced(subset, "outage_excess_post_mse_vs_control")),
                               "outage_nis_per_observed_cell": None if scenario == "global" else float(_balanced(subset, "outage_nis_per_observed_cell")),
                               "restored_nis_per_observed_cell": float(_balanced(subset, "restored_nis_per_observed_cell")),
                               "recovery": None if scenario == "control" else {
                                   "n_pairs": len(subset), "recovered": len(recover), "right_censored": len(subset) - len(recover),
                                   "median_s_among_recovered": float(np.median(recover) * data.DT_S) if recover else None}}
    return {"state_dim": model.transition.shape[0], "tau_s": model.shared_tau_s,
            "train_moment_rmse": model.moment_rmse, "fitted_decay_s": model.fitted_decay_s,
            "open_loop_rmse": np.sqrt(_balanced(forecasts, "mse")).tolist(),
            "open_loop_mse_by_condition": {c: v.tolist() for c, v in _condition_means(forecasts, "mse").items()},
            "mask_summary": summaries, "windows": rows}


def _audit(model: Model, V: np.ndarray, r: np.ndarray, mask: np.ndarray, y: np.ndarray) -> dict:
    """Independent dense update on a real row, plus masked-input and pole-equivalence checks."""
    small = np.zeros_like(mask)
    small[np.flatnonzero(mask)[:RANK + 16]] = True
    compressed = _projection(V, r, small)
    z, outside, n = compressed.reduce(y)
    hidden = np.where(small, y, np.nan)
    hz, ho, hn = compressed.reduce(hidden)
    np.testing.assert_array_equal(z, hz)
    np.testing.assert_array_equal(outside, ho)
    assert n == hn == RANK + 16

    H = np.zeros((small.sum(), len(model.transition)))
    H[:, model.emission_slice] = V[small]
    P0 = model.stationary
    S = H @ P0 @ H.T + np.diag(r[small])
    innovation = y[0, small]
    K = np.linalg.solve(S, H @ P0).T
    L = np.eye(len(P0)) - K @ H
    dense_post = L @ P0 @ L.T + (K * r[small]) @ K.T
    B = _emissions(model, {"small": compressed})["small"]
    mu, cov, nis, _ = update_latent_blocks(np.zeros(len(P0)), P0, [(B, z[0], UNIT_NOISE, ALL_ACTIVE)])
    dense_mean = K @ innovation
    dense_nis = float(innovation @ np.linalg.solve(S, innovation))
    errors = [float(np.max(np.abs(mu - dense_mean))), float(np.max(np.abs(cov - dense_post))),
              abs(nis + outside[0] - dense_nis) / max(1.0, abs(dense_nis))]
    assert max(errors) < 1e-8, errors

    a, b = 1 / np.asarray(model.fitted_decay_s)
    amp = np.diag(P0)[RANK:]
    direct = _discrete("equivalent", a, b, amp, data.DT_S, None, 0.0)
    T = np.block([[np.zeros((RANK, RANK)), np.eye(RANK)], [np.diag(b), -np.diag(b)]])
    np.testing.assert_allclose(T @ model.transition, direct.transition @ T, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(T @ model.innovation @ T.T, direct.innovation, atol=1e-9, rtol=1e-9)
    return {"original_observations": int(small.sum()), "dense_mean_max_abs": errors[0],
            "dense_cov_max_abs": errors[1], "dense_nis_rel": float(errors[2]),
            "masked_nan_invariance": True, "equal_pole_direct_state_equivalence": True}


def run(root: Path, segmentation: Path) -> dict:
    t0 = time.perf_counter()
    records = data.load_development(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    ids = np.asarray(contract["channel_ids"])
    x = _soma_x(segmentation, ids)
    masks, sides, probe = _masks(x)
    assert all(not np.any(mask & probe) for mask in masks.values())
    assert all(masks[f"slab_{k}"].sum() == masks[f"dispersed_{k}"].sum() for k in sides)
    protocol = {"input_sha256": manifest["contract_sha256"], "segmentation_sha256": SEGMENTATION_SHA256,
                "trace_sha256_by_condition": {k: v["array_sha256"] for k, v in manifest["trace_audit"].items()},
                "n_animals": 1, "conditions": [r.name for r in records], "reserved_conditions": contract["reserved_conditions"],
                "n_cells": N_CELLS, "rank": RANK, "dt_s_nominal": data.DT_S, "forecast_leads_frames": data.HORIZON_FRAMES,
                "tau_validation_grid_s": TAU_GRID_S, "decay_fit_grid_s": DECAY_GRID_S.tolist(), "moment_lags_frames": MOMENT_LAGS,
                "window_frames": {"warm": WARM, "drop": DROP, "restore": RESTORE},
                "centroid_x_cut": float(np.median(x)), "n_probes_by_side": {k: int(v.sum()) for k, v in sides.items()},
                "n_observed_by_mask": {k: int(m.sum()) for k, m in masks.items()} | {"global": 0},
                "mask_sha256": {k: hashlib.sha256(np.packbits(m)).hexdigest() for k, m in masks.items()},
                "seed": data.SEED, "probe_trace_ids": ids[probe].tolist(),
                "recovery_rms_training_sd": RECOVERY_RMS, "recovery_consecutive_frames": RECOVERY_STREAK}
    locked = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    print(f"[Z1.4–5] locked {locked}; {len(records)} development conditions; taxis sealed", flush=True)
    center, scale, V, r, z = _fit_chart(records)
    models = fit_models(z, np.square(V).T @ r, data.DT_S)
    projections = {name: _projection(V, r, keep) for name, keep in masks.items()}
    val = _windows(records, contract["development_conditions"], "validation", {"control": projections["control"]}, probe, center, scale)
    validation = _validate_models(models, val, {"control": projections["control"]}, V[probe])
    best = min((i for i, m in enumerate(models) if m.shared_tau_s is not None), key=lambda i: validation[i]["selection_risk"])
    selected = [m for m in models if m.shared_tau_s is None] + [models[best]]
    print(f"[Z1.4] validation selected shared tau={models[best].shared_tau_s:g}s", flush=True)
    audits = _audit(models[best], V, r, masks["slab_lower_x"], (records[0].validation[:1] - center) / scale)
    audits["probe_never_assimilated_and_dispersed_count_matched"] = True
    dev = _windows(records, contract["development_conditions"], "dev_test", projections, probe, center, scale)
    return {"schema": "magi_v2.z1_calcium_occlusion.v1", "protocol": protocol, "protocol_sha256": locked,
            "scope": "single fish, released fluorescence, within-condition development; artificial masks",
            "n_validation_windows": len(val), "n_dev_windows": len(dev), "selection": validation,
            "selected_tau_s": models[best].shared_tau_s, "numeric_audit": audits,
            "development": {m.name: _evaluate(m, dev, projections, V[probe], sides) for m in selected},
            "elapsed_s": time.perf_counter() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.segmentation)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in result["development"].items():
        print(f"[Z1.5] {name}: open-loop RMSE {np.round(row['open_loop_rmse'], 4)}, "
              f"slab recovery {row['mask_summary']['slab']['recovery']}", flush=True)


if __name__ == "__main__":
    main()
