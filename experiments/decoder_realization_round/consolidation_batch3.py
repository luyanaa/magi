"""Freeze and run D5.4, then D6-pre; no independent scores are read by freeze."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
ROOT = ROUND_DIR.parents[1]
H6_DIR = ROOT / "experiments" / "toyoshima_rollout_h6_round"
for path in (ROOT, ROUND_DIR, H6_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from decoder import AutonomousRealizationGenerator
from decoder.integrated_magi_d import IntegratedMAGIDGenerator
from decoder.stochastic_baselines import StochasticPersistenceBaseline
import d2_orthogonal_coupled_residual as d2
from d5_1_2_baselines_and_calibration import _stack_states
from batch3_data import build_manifest, fold_record, load_record, verify_manifest
from batch3_scoring import score_free, score_w46, select_origins, stability
from batch3_statistics import d6_decision, summarize


SPEC = {
    "schema": "magi_d.consolidation_batch3.v1",
    "folds": [0, 1, 2],
    "seeds": [20261206, 20261207, 20261208],
    "standard_splits": [[[0, 6], [6, 8], [8, 10]], [[0, 8], [8, 10], [10, 12]], [[0, 10], [10, 12], [12, "n"]]],
    "compact_splits_in_H": [[[1, 12], [12, 22], [22, 30]], [[1, 20], [20, 30], [30, 38]], [[1, 28], [28, 38], [38, 46]]],
    "w46_offsets_H": [4, 5, 6],
    "w46_max_origins": 8,
    "w46_draws": 64,
    "free_draws": 32,
    "free_short_steps": {"compact": 7, "standard": 10},
    "free_long_seconds": 180,
    "frame_diagnostic_draws": 8,
    "bootstrap_draws": 6000,
    "bootstrap_seed": 919171,
    "d5.4": {
        "arms": ["D5B", "Integrated", "StochPersist"],
        "tracks": ["development:standard", "external:standard", "external:compact"],
        "external_es_noninferiority": 0.03,
        "joint9d_floor": 0.70,
        "venkat_std_ratio_ceiling": 1.35,
    },
    "d6-pre": {
        "arms": ["Markov", "Filtered", "Trace", "TDEPCA", "LagY"],
        "history_arms": ["Trace", "TDEPCA", "LagY"],
        "tracks": ["external:compact", "external:standard:fold2:observed180"],
        "primary": "external standard Fold 2 with both W46 and full observed 180s",
        "endpoints": ["w46.es_path", "free_180.es_path"],
        "multiplicity": "intersection-union within arm; Bonferroni across three arms (95% familywise)",
        "vdr_bounds": [0.5, 2.0],
        "std_ratio_bounds": [0.5, 1.8],
        "history_grid": {
            "max_lag_macro_cap": 8,
            "min_fit_rows": 4,
            "history_lags_macro": [1, 2, 3, 4, 6, 8],
            "trace_taus_macro": [1, 2, 4, 8],
            "lagy_lags_macro": [1, 2, 4, 8],
            "target_rank": 8,
            "tdepca_ranks": [2, 4, 8],
            "lagy_rank": 8,
            "alpha_grid": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
            "feature_clip": 8.0,
            "correction_clip_std": 4.0,
        },
    },
}
OUT_DIR = ROUND_DIR / "batch3_run"
FILE_NAMES = {"d5.4": "d5_4_results.json", "d6-pre": "d6_pre_results.json"}


def _sha(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _dump(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _code_hashes():
    files = [*ROUND_DIR.glob("batch3_*.py"), *H6_DIR.glob("h6_*.py"), *ROOT.glob("decoder/*.py"),
             Path(__file__), ROUND_DIR / "d5_path_scoring.py", ROUND_DIR / "d5_1_2_baselines_and_calibration.py",
             ROUND_DIR / "d5_3_integrated_magi_d.py", ROUND_DIR / "d2_orthogonal_coupled_residual.py"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def freeze(out_dir: Path):
    manifest = build_manifest()
    rows = manifest["records"]
    census = Counter(r["tier"] for r in rows)
    census["external_standard"] = sum(r["tier"] == "external" and r["standard"] for r in rows)
    census["external_observed_180"] = sum(r["tier"] == "external" and r["observed_180"] for r in rows)
    if census != {"development": 41, "external": 136, "external_standard": 76, "external_observed_180": 65}:
        raise ValueError(f"Unexpected frozen input support: {dict(census)}")
    if len({r["record_key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate record IDs in the protocol manifest")
    payload = {"spec": SPEC, "input_code_sha256": _code_hashes(), "manifest": manifest, "census": dict(census)}
    lock = {**payload, "protocol_sha256": _sha(payload)}
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "protocol_lock.json"
    if target.exists():
        if _read(target) != lock:
            raise ValueError("Protocol already frozen with different inputs; do not reuse its output directory")
    else:
        _dump(target, lock)
    print(f"FROZEN {lock['protocol_sha256']} | {manifest['manifest_sha256']} | {dict(census)}", flush=True)
    return lock


def _locked_protocol(out_dir):
    lock = _read(out_dir / "protocol_lock.json")
    payload = {k: v for k, v in lock.items() if k != "protocol_sha256"}
    if _sha(payload) != lock["protocol_sha256"] or lock["spec"] != SPEC or lock["input_code_sha256"] != _code_hashes():
        raise ValueError("Protocol or frozen code changed; refusing to score held-out data")
    return lock


def _fits_at_seed(p, h, seed, replicated):
    fs, fe, cs, ce = (p[k] for k in ("fit_start", "fit_end", "cal_start", "cal_end"))
    cols = ("y_std", "x", "s", "o")
    fit = [p[k][fs:fe] for k in cols]
    cal = [p[k][cs:ce] for k in cols]
    args = (p["chart"], *fit, *cal)
    kwargs = dict(dt=p["dt"], step_frames=h, seed=seed)
    integrated = IntegratedMAGIDGenerator().fit(*args, **kwargs)
    if not replicated:
        return integrated
    return {
        "D5B": AutonomousRealizationGenerator().fit(*args, **kwargs),
        "Integrated": integrated,
        "StochPersist": StochasticPersistenceBaseline().fit(fit[0], cal[0], step_frames=h, seed=seed),
    }


def _roll(arm, gen, p, origins, steps, draws, seed, h):
    y = p["y_std"]
    rng = np.random.default_rng(seed)
    if arm == "StochPersist":
        initial = np.tile(y[origins], (draws, 1))
        paths = gen.rollout_simulate(initial, steps * h, rng=rng)
    else:
        states = [gen.initial_state_at(int(u), *(p[k][:u + 1] for k in ("y_std", "x", "s", "o"))) for u in origins]
        batch = gen._stack_batch_states(states, draws) if arm == "Integrated" else _stack_states(states, draws)
        paths, _ = gen.rollout_simulate(batch, steps, num_samples=draws * len(origins), rng=rng, stochastic=True)
    return paths.reshape(draws, len(origins), steps * h, y.shape[1])


def _score_arm(short_path, free_path, p, origin, origins, h, short_frames, long_frames, observed, diagnostics):
    y = p["y_std"]
    fr = free_path[:, 0]
    return {
        "w46": score_w46(short_path, y, origins, h, p["chart"], diagnostics=diagnostics),
        "free_short": score_free(fr[:, :short_frames], y[origin + 1 : origin + 1 + short_frames]),
        **({"stability_180": stability(fr[:, :long_frames])} if len(fr[0]) >= long_frames else {}),
        **({"free_180": score_free(fr[:, :long_frames], y[origin + 1 : origin + 1 + long_frames])} if observed else {}),
    }


def _one_record(stage, row, track, folds):
    rec = load_record(row)
    d54 = stage == "d5.4"
    if not d54:
        from batch3_history import fit_history_heads, roll_history_paths
    all_rows = []
    for fold in folds:
        record, fold_spec = fold_record(rec, track, fold)
        p = d2._prepare_record(record, fold_spec)
        h = int(record["H_step"])
        origins = select_origins(p["test_start"], p["test_end"], h, SPEC["w46_max_origins"])
        origin = int(origins[0])
        u_free = np.array([origin])
        short_frames = h * SPEC["free_short_steps"][track]
        long_frames = math.ceil(SPEC["free_long_seconds"] * float(record["rate_hz"]))
        long_steps = (long_frames + h - 1) // h
        observed = track == "standard" and fold == 2 and row["observed_180"]
        if origin + short_frames >= p["test_end"] or (observed and origin + long_frames >= p["test_end"]):
            raise ValueError(f"Incomplete frozen free-run window: {row['record_key']} {track}/{fold}")
        if not d54 and not observed:
            long_steps = short_frames // h
        # Distinct, repeatable streams by record, fold, track and seed; all matched arms see the same seeds.
        stream = int(_sha([row["record_key"], track, fold])[:8], 16)
        for seed in SPEC["seeds"]:
            fit_seed, w_seed, fr_seed = map(int, np.random.SeedSequence([seed, stream]).generate_state(3))
            fits = _fits_at_seed(p, h, fit_seed, d54)
            metadata = {}
            scores = {}

            def score(arm, short_path, free_path):
                for case, value in _score_arm(short_path, free_path, p, origin, origins, h,
                                              short_frames, long_frames, observed, d54).items():
                    scores.setdefault(case, {})[arm] = value

            if d54:
                for arm, gen in fits.items():
                    score(arm, _roll(arm, gen, p, origins, 6, SPEC["w46_draws"], w_seed, h),
                          _roll(arm, gen, p, u_free, long_steps, SPEC["free_draws"], fr_seed, h))
                integrated = fits["Integrated"]
                metadata = {k: float(getattr(integrated, k + "_")) for k in ("macro_cov_scale", "anchor_budget_scale", "res_budget_scale")}
            else:
                probe = fit_history_heads(fits, p, record, SPEC[stage])
                short = roll_history_paths(probe, origins, 6, SPEC["w46_draws"], w_seed)
                free = roll_history_paths(probe, u_free, long_steps, SPEC["free_draws"], fr_seed)
                for arm in SPEC[stage]["arms"]:
                    score(arm, short[arm], free[arm])
                metadata = probe.metadata
            all_rows.append({
                **{k: row[k] for k in ("tier", "cohort", "sample_id", "record_key", "cluster_id")},
                "source_block": row["source_group"] if row["cohort"].startswith("HF_") else row["cluster_id"],
                "fold": fold, "seed": seed, "track": track, "fit_seed": fit_seed, "w_seed": w_seed, "fr_seed": fr_seed,
                "frames": {k: p[k] for k in ("fit_start", "fit_end", "cal_start", "cal_end", "test_start", "test_end")},
                "H": h, "dt": p["dt"], "w46_origins": origins.tolist(), "free_origin": origin,
                "short_seconds": short_frames * p["dt"], "long_observed": observed,
                "metadata": metadata, "scores": scores,
            })
    return all_rows


def _jobs(stage, records):
    folds = tuple(SPEC["folds"])
    for row in records:
        if stage == "d5.4":
            if row["standard"]:
                yield row, "standard", folds
            if row["tier"] == "external":
                yield row, "compact", folds
        elif row["tier"] == "external":
            if row["observed_180"]:
                yield row, "standard", (2,)
            yield row, "compact", folds


def _verify_rows(rows, record, track, folds):
    keys = [(r["record_key"], r["track"], r["fold"], r["seed"]) for r in rows]
    if sorted(keys) != sorted((record["record_key"], track, f, s) for f in folds for s in SPEC["seeds"]):
        raise ValueError(f"Missing or duplicate paired task: {record['record_key']} {track}")


def _d54_checks(summary):
    opts = SPEC["d5.4"]
    pool = summary["development:standard"]
    venkat = summary["development:standard:HF_Venkatachalam2024"]["w46"]["pairs"]["Integrated"]["std_ratio"]
    raw = summary["development:standard:RawRandi_clean14"]["w46"]["pairs"]["Integrated"]["joint_9d_cov90"]
    all_dev_cov = pool["w46"]["pairs"]["Integrated"]["joint_9d_cov90"]
    check = {
        "dev_venkat_std_ratio": bool(venkat.get("n_units") and venkat["candidate"] <= opts["venkat_std_ratio_ceiling"]
                                      and abs(venkat["candidate"] - 1) < abs(venkat["reference"] - 1)),
        "dev_rawrandi_joint9d_improvement_and_pooled_floor": bool(
            raw.get("n_units") and raw["candidate"] > raw["reference"] and all_dev_cov["candidate"] >= opts["joint9d_floor"]),
    }
    for track in ("standard", "compact"):
        p = summary[f"external:{track}"]
        stat = p["w46"]["pairs"]["Integrated"]["es_norm"]
        stable = p["stability_180"]["valid"]["Integrated"]
        check[f"external_{track}_es_noninferior"] = stat.get("relative_ci95", [-1.0])[0] >= -opts["external_es_noninferiority"]
        check[f"external_{track}_joint9d_floor"] = p["w46"]["pairs"]["Integrated"]["joint_9d_cov90"].get("candidate", 0.0) >= opts["joint9d_floor"]
        check[f"external_{track}_180s_stability"] = bool(stable["n_finite"] == stable["n_tasks"] and stable["median_vdr"] is not None
                                                        and 0.5 <= stable["median_vdr"] <= 2.0)
    return check


def run(stage, out_dir: Path, workers: int):
    start = time.monotonic()
    lock = _locked_protocol(out_dir)
    digest = lock["protocol_sha256"]
    if stage == "d6-pre" and _read(out_dir / FILE_NAMES["d5.4"])["protocol_sha256"] != digest:
        raise ValueError("D5.4 must finish under this protocol before D6-pre")
    verification = verify_manifest(lock["manifest"])
    if verification["files_hash_checked"] != verification["files_size_checked"]:
        raise ValueError("A frozen source is missing its content hash")
    checkpoints = out_dir / f"{stage}_records"
    checkpoints.mkdir(exist_ok=True)
    jobs = list(_jobs(stage, lock["manifest"]["records"]))
    rows = []
    pending = []
    for row, track, folds in jobs:
        target = checkpoints / (_sha([row["record_key"], track])[:20] + ".json")
        if target.exists():
            cached = _read(target)
            if cached["protocol_sha256"] != digest:
                raise ValueError(f"Wrong protocol for {target.name}")
            _verify_rows(cached["rows"], row, track, folds)
            rows.extend(cached["rows"])
        else:
            pending.append((row, track, folds, target))
    completed = len(jobs) - len(pending)
    print(f"START {stage} | {len(jobs)} record-tracks | {completed} already complete | {digest[:16]}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_one_record, stage, r, t, f): (r, t, f, p) for r, t, f, p in pending}
        for future in as_completed(futures):
            row, track, folds, target = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                for other in futures:
                    other.cancel()
                raise RuntimeError(f"{stage} failed for {row['record_key']} {track}") from exc
            _verify_rows(result, row, track, folds)
            _dump(target, {"protocol_sha256": digest, "rows": result})
            rows.extend(result)
            completed += 1
            if completed == 1 or completed % 20 == 0 or completed == len(jobs):
                print(f"PROGRESS {stage} {completed}/{len(jobs)} | {time.monotonic() - start:.1f}s", flush=True)
    _locked_protocol(out_dir)
    rows.sort(key=lambda r: (r["tier"], r["track"], r["cohort"], r["record_key"], r["fold"], r["seed"]))
    stats = summarize(rows, SPEC, stage)
    decision = d6_decision(stats, SPEC) if stage == "d6-pre" else _d54_checks(stats)
    payload = {"stage": stage, "protocol_sha256": digest, "elapsed_s": time.monotonic() - start,
               "record_tracks": len(jobs), "n_tasks": len(rows), "summary": stats, "decision": decision, "rows": rows}
    _dump(out_dir / FILE_NAMES[stage], payload)
    print(f"DONE {stage} | {len(rows)} matched tasks | {payload['elapsed_s']:.2f}s | {decision}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "d5.4", "d6-pre"))
    cli.add_argument("--out-dir", type=Path, default=OUT_DIR)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze(args.out_dir)
    else:
        run(args.stage, args.out_dir, args.workers)


if __name__ == "__main__":
    main()
