"""Real Z1 direct-OU sweep of full-frame gaps and fixed recovery budgets.

Compare the damaged history to a no-gap history under the *same* recovered
sensor mask. Absolute probe error distinguishes useful recovery from a small
paired discrepancy caused by both open-loop trajectories decaying to zero.
Only the manifest-verified ZAPBench development cache is read.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
    from . import z1_calcium_occlusion as z1, zapbench_z1_data as data
    from .z1_calcium_models import Model, fit_direct_ou
else:
    import z1_calcium_occlusion as z1
    import zapbench_z1_data as data
    from z1_calcium_models import Model, fit_direct_ou

GAPS = (3, 6, 12, 24, 48)
BUDGETS = (0, 32, 64, 128, 256, 448, 896, 1792, 3584)
BUDGET_SEED = data.SEED + 1
RESTORE_START = z1.WARM + max(GAPS)
WINDOW = RESTORE_START + z1.RESTORE
State = tuple[np.ndarray, np.ndarray]


def _budget_masks(x: np.ndarray, eligible: np.ndarray) -> dict[int, np.ndarray]:
    lower = x < np.median(x)
    rng = np.random.default_rng(BUDGET_SEED)
    orders = [rng.permutation(np.flatnonzero(eligible & side)) for side in (lower, ~lower)]
    masks = {}
    for k in BUDGETS:
        mask = np.zeros_like(eligible)
        for order in orders:
            mask[order[:k // 2]] = True
        if mask.sum() != k or np.any(mask & ~eligible):
            raise ValueError(f"Cannot allocate {k} recovery observations from the frozen eligible cells")
        masks[k] = mask
    np.testing.assert_array_equal(masks[BUDGETS[-1]], eligible)
    return masks


def _predictor(model: Model, frames: int):
    decay = model.transition.diagonal() ** frames
    outer = decay[:, None] * decay
    Q = model.innovation if frames == 1 else model.stationary * (1 - outer)

    def predict(state: State) -> State:
        mean, P = state
        return decay * mean, outer * P + Q
    return predict


@dataclass(frozen=True)
class Readings:
    loading: np.ndarray
    compact: np.ndarray
    outside: np.ndarray
    count: int

    @classmethod
    def prepare(cls, projection: z1.Projection, y: np.ndarray) -> Readings:
        compact, outside, n = projection.reduce(y)
        return cls(projection.loading, compact, outside, n)

    def update(self, prior: State, frame: int) -> tuple[State, float]:
        d = self.loading.shape[0]  # may be smaller than the latent rank
        obs = (self.loading, self.compact[frame], z1.UNIT_NOISE[:d], z1.ALL_ACTIVE[:d])
        mean, P, nis, _ = update_latent_blocks(*prior, [obs])
        return (mean, P), float((nis + self.outside[frame]) / self.count)


def _prefix(predict, equilibrium: np.ndarray, readings: Readings) -> dict[int, State]:
    # Boundary j is the state after exactly j measurements, before frame j.
    wanted = {RESTORE_START, *(RESTORE_START - gap for gap in GAPS)}
    saved = {}
    state = np.zeros(len(equilibrium)), equilibrium
    for t in range(RESTORE_START):
        state, _ = readings.update(predict(state), t)
        if t + 1 in wanted:
            saved[t + 1] = state
    return saved


def _restore(predict, state: State, readings: Readings | None, readout: np.ndarray) -> tuple[np.ndarray, float | None]:
    posterior = np.empty((z1.RESTORE, readout.shape[1]))
    sum_nis = 0.0
    for t in range(z1.RESTORE):
        state = predict(state)
        if readings is not None:
            state, nis = readings.update(state, t)
            sum_nis += nis
        posterior[t] = state[0]
    return posterior @ readout.T, sum_nis / z1.RESTORE if readings is not None else None


def _audit(predict, skip, initial: State, projection: z1.Projection, y: np.ndarray,
           V: np.ndarray, r: np.ndarray) -> dict:
    """On a real window, compare skip vs recursive prediction and <rank QR vs dense."""
    iterated = initial
    length = max(GAPS)
    closed = skip(initial)
    for _ in range(length):
        iterated = predict(iterated)
    np.testing.assert_allclose(iterated[0], closed[0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(iterated[1], closed[1], atol=1e-10, rtol=1e-10)
    state = predict(closed)
    sample = y[None]
    comp = Readings.prepare(projection, sample)
    compact_post, nis = comp.update(state, 0)
    cells = projection.cells
    with_nan = np.full_like(sample, np.nan)
    with_nan[:, cells] = sample[:, cells]
    poisoned, poisoned_nis = Readings.prepare(projection, with_nan).update(state, 0)
    np.testing.assert_array_equal(poisoned[0], compact_post[0])
    np.testing.assert_array_equal(poisoned[1], compact_post[1])
    assert nis == poisoned_nis

    mean, P = state
    H, v = V[cells], r[cells]
    res = y[cells] - H @ mean
    S = (H @ P) @ H.T + np.diag(v)
    K = np.linalg.solve(S, H @ P).T
    T = np.eye(len(mean)) - K @ H
    dense = mean + K @ res, T @ P @ T.T + (K * v) @ K.T
    dense_nis = float(res @ np.linalg.solve(S, res)) / len(res)
    errors = [float(np.max(np.abs(a - b))) for a, b in zip(compact_post, dense)]
    errors.append(abs(nis - dense_nis) / max(1.0, abs(dense_nis)))
    if max(errors) > 1e-9:
        raise RuntimeError(f"Low-budget QR and dense update disagree: {errors}")
    return {"checked_gap_frames": length,
            "gap_skip_mean_error": float(np.max(np.abs(iterated[0] - closed[0]))),
            "gap_skip_cov_error": float(np.max(np.abs(iterated[1] - closed[1]))),
            "checked_observations": len(res), "dense_mean_error": errors[0], "dense_cov_error": errors[1],
            "dense_nis_rel_error": errors[2], "masked_nan_invariance": True}


def _mse(y: np.ndarray, target: np.ndarray) -> np.ndarray:
    delta = y - target
    return np.einsum("tc,tc->t", delta, delta) / delta.shape[1]


def _summary(rows: list[dict], gap: int, budget: int) -> dict:
    recovered = [row["recovery_frame"] for row in rows if row["recovery_frame"] is not None]
    rmse_keys = ("first_prior_mse", "restoration_mse", "no_gap_mse", "paired_gap_mse")
    return {"gap_frames": gap, "gap_s": gap * data.DT_S, "budget": budget, "n_windows": len(rows),
            "immediate": recovered.count(0), "within_five_frames": sum(f < 5 for f in recovered),
            "recovered": len(recovered), "right_censored": len(rows) - len(recovered),
            "median_s_among_recovered": float(np.median(recovered) * data.DT_S) if recovered else None,
            **{key.replace("_mse", "_rmse"): np.sqrt(z1._balanced(rows, key)).tolist() for key in rmse_keys},
            "nis_per_observed_cell": float(z1._balanced(rows, "nis_per_observed_cell")) if budget else None}


def run(root: Path, segmentation: Path) -> dict:
    start = time.perf_counter()
    records = data.load_development(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ids = np.asarray(manifest["contract"]["channel_ids"])
    x = z1._soma_x(segmentation, ids)
    _, _, probe = z1._masks(x)
    masks = _budget_masks(x, ~probe)
    lock = {"input_sha256": manifest["contract_sha256"], "segmentation_sha256": z1.SEGMENTATION_SHA256,
            "trace_sha256_by_condition": {k: v["array_sha256"] for k, v in manifest["trace_audit"].items()},
            "reserved_conditions": manifest["contract"]["reserved_conditions"], "n_animals": 1,
            "conditions": [r.name for r in records], "model": "direct_ou", "latent_dim": z1.RANK,
            "n_cells": len(ids), "dt_s_nominal": data.DT_S, "warm_frames_before_longest_gap": z1.WARM,
            "window_frames": WINDOW, "restoration_start_in_window": RESTORE_START, "restore_frames": z1.RESTORE,
            "gap_frames": GAPS, "budgets": BUDGETS, "budget_seed": BUDGET_SEED,
            "probe_trace_ids": ids[probe].tolist(), "mask_sha256": {k: hashlib.sha256(np.packbits(v)).hexdigest() for k, v in masks.items()},
            "reference": "same recovery mask, no gap before restoration",
            "recovery_rms_training_sd": z1.RECOVERY_RMS, "recovery_consecutive_frames": z1.RECOVERY_STREAK}
    digest = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
    print(f"[Z1 OU sweep] locked {digest}; {len(records)} development conditions; taxis sealed", flush=True)
    center, scale, V, r, z = z1._fit_chart(records)
    model = fit_direct_ou(z, np.square(V).T @ r, data.DT_S)
    readout = V[probe]
    projections = {k: z1._projection(V, r, masks[k]) for k in BUDGETS if k}
    steps = {g: _predictor(model, g) for g in GAPS}
    predict = _predictor(model, 1)
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    windows = []
    audits = None
    for rec, span in zip(records, manifest["contract"]["development_conditions"], strict=True):
        if len(rec.dev_test) < WINDOW:
            raise ValueError(f"{rec.name}: no complete nonoverlapping development window")
        for lo in range(0, len(rec.dev_test) - WINDOW + 1, WINDOW):
            y = (rec.dev_test[lo:lo + WINDOW] - center) / scale
            first = span["dev_test"][0] + lo
            windows.append({"condition": rec.name, "first_frame": first, "restoration_frame": first + RESTORE_START})
            prefix = _prefix(predict, model.stationary, Readings.prepare(projections[BUDGETS[-1]], y[:RESTORE_START]))
            if audits is None:
                audits = _audit(predict, steps[max(GAPS)], prefix[z1.WARM], projections[BUDGETS[1]], y[RESTORE_START], V, r)
            target = y[RESTORE_START:, probe]
            no_gap = prefix[RESTORE_START]
            initial = {g: steps[g](prefix[RESTORE_START - g]) for g in GAPS}
            first_prior_mse = {g: float(np.mean((readout @ predict(s)[0] - target[0]) ** 2)) for g, s in initial.items()}
            for k in BUDGETS:
                received = Readings.prepare(projections[k], y[RESTORE_START:]) if k else None
                ref, _ = _restore(predict, no_gap, received, readout)
                ref_mse = _mse(ref, target).tolist()
                for g in GAPS:
                    post, nis = _restore(predict, initial[g], received, readout)
                    paired = _mse(post, ref)
                    groups[(g, k)].append({"condition": rec.name, "first_frame": first,
                                           "recovery_frame": z1._recover(np.sqrt(paired)),
                                           "first_prior_mse": first_prior_mse[g], "restoration_mse": _mse(post, target).tolist(),
                                           "no_gap_mse": ref_mse, "paired_gap_mse": paired.tolist(),
                                           "nis_per_observed_cell": nis})
    return {"schema": "magi_v2.z1_ou_recovery_sweep.v1", "scope": "single fish, within-condition development; artificial global gaps",
            "protocol_sha256": digest, "protocol": lock, "training_decay_s": model.fitted_decay_s[0],
            "windows": windows, "numeric_audit": audits,
            "grid": [{**_summary(groups[(g, k)], g, k), "event_scores": groups[(g, k)]} for g in GAPS for k in BUDGETS],
            "elapsed_s": time.perf_counter() - start}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--segmentation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = run(args.root, args.segmentation)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z1 OU sweep] {len(results['grid'])} paired settings × {len(results['windows'])} windows; "
          f"low-budget dense audit passed; {results['elapsed_s']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
