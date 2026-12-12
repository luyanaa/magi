"""Run the PI3 IBL wheel-target behavior stage from hash-pinned local sidecars.

No network and no neural byte read.  The runner verifies the 36 archived
sidecars, decodes the pinned trial table and wheel/Bpod clocks under the locked
interpreter, and scores the wheel+task behavior baseline at the four frozen
horizons on the paired 112 fit rows and 151 evaluation origins.

The neural arms are not evaluated here.  The runner emits the exact 42-range
admission manifest and names the missing local SHA-256 files so the opt-in
neural runner can be executed later without any new source or network access.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0
from . import m3_ibl_launch_intake as intake
from . import pi3_ibl_assay as assay

PROTOCOL = {"path": "results/magi_hg/pi3_ibl_v1_1_protocol.json",
            "sha256": "2067b416c56da5a2ba74264620cbe5646e365ed0dd0d284d2339c3810fb9f55b"}
M0 = {"path": "results/magi_hg/m0_ibl_v1_protocol.json",
      "sha256": "afbe22e4e8534c23ec0eac3f863922a53a55eaeff02d4bc48ea843658a685a82"}
SIDECAR_ROOT = Path("~/Library/Caches/magi-hg/ibl-m3-short-replication-v1")


def _sha_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def _array_sha(values) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _sidecar_key(pin: dict) -> str:
    return hashlib.sha256(pin["url"].encode()).hexdigest() + Path(urlsplit(pin["url"]).path).suffix


def _verified_sidecars(row: dict, root: Path) -> tuple[dict, dict]:
    files, receipts = {}, {}
    for slot, pin in row["sidecars"].items():
        path = root / _sidecar_key(pin)
        assay.require(path.is_file() and not path.is_symlink(), f"Missing or symlinked sidecar {slot} for {row['subject']}")
        count, digest = intake.src.PublicSources._inspect(path, pin["bytes"], pin["bytes"], pin["sha256"], None)
        files[slot] = path
        receipts[slot] = {"bytes": int(count), "sha256": digest, "url": pin["url"],
                          "listed_etag": pin["listed_etag"]}
    assay.require(set(files) == set(intake.temporal.SIDECARS), "Sidecar slots differ from the frozen six")
    return files, receipts


def _phase_coverage(wheel_t, wheel_x, trials, spans, gate) -> list[dict]:
    t, x = assay._wheel(wheel_t, wheel_x)
    rows = []
    for span in spans:
        start, end = int(span[0]), int(span[1])
        first = int(np.searchsorted(t, start, side="left"))
        last = int(np.searchsorted(t, end, side="left"))
        gaps = np.diff(t[first:last]) if last - first > 1 else np.array([0.0])
        complete = int(np.count_nonzero((trials["intervals_0"] >= start)
                                        & (trials["intervals_1"] <= end)
                                        & np.isfinite(trials["intervals_0"])
                                        & np.isfinite(trials["intervals_1"])))
        rows.append({
            "span_s_half_open": [start, end],
            "wheel_samples": int(last - first),
            "wheel_first_s": float(t[first]) if last > first else None,
            "wheel_last_s": float(t[last - 1]) if last > first else None,
            "wheel_max_gap_s": float(np.max(gaps)),
            "wheel_coverage_pass": bool(t[0] < start and end <= t[-1]),
            "complete_trials": complete,
            "task_coverage_pass": bool(complete >= gate["min_scored_window_trials"]),
            "trial_events": {key: int(np.count_nonzero((trials[key] >= start) & (trials[key] < end)))
                             for key in assay.TASK_KEYS},
        })
    return rows


def _target_audit(wheel_t, wheel_x, origins, horizon_ms) -> dict:
    result = assay.targets(wheel_t, wheel_x, origins, horizon_ms)
    return {"n": int(len(origins)), "available": int(result["valid"].sum()),
            "missing": int((~result["valid"]).sum()),
            "min_window_samples": int(result["samples"].min()) if len(result["samples"]) else 0,
            "target_sha256": _array_sha(result["target"][result["valid"]])}


def _feature_audit(wheel_t, wheel_x, origins) -> dict:
    _, counts = assay.wheel_features(wheel_t, wheel_x, origins)
    return {"rows": int(len(origins)), "columns": int(counts.shape[1]),
            "rows_with_any_empty_window": int((counts == 0).any(axis=1).sum()),
            "rows_with_all_windows_supported": int((counts >= 1).all(axis=1).sum()),
            "min_window_samples": int(counts.min()) if counts.size else 0,
            "median_window_samples": float(np.median(counts)) if counts.size else 0.0}


def _neural_manifest(causal: dict, cohort: list[str]) -> dict:
    animals = {row["subject"]: row for row in causal["animals"]}
    assay.require([row["subject"] for row in causal["animals"]] == cohort,
                  "Archived causal-context animal order differs from the PI3 cohort")
    ranges, by_subject = [], {}
    for subject in cohort:
        rows = animals[subject]["transport"]["ranges"]
        by_subject[subject] = len(rows)
        for row in rows:
            ranges.append({**row, "subject": subject})
    unique = {}
    for row in ranges:
        unique.setdefault(row["sha256"], row)
    total = sum(row["bytes"] for row in ranges)
    assay.require(len(ranges) == 42 and total == 113434412 and len(unique) == 36,
                  "Archived neural receipt count, bytes or unique digests changed")
    return {"ranges": len(ranges), "unique_sha256": len(unique), "bytes": total,
            "per_subject_ranges": by_subject,
            "receipts": ranges,
            "unique": [{"sha256": row["sha256"], "bytes": row["bytes"],
                        "object_bytes": row["object_bytes"], "url": row["url"],
                        "byte_range_half_open": row["byte_range_half_open"],
                        "purpose": row["purpose"], "row_group": row["row_group"],
                        "subjects": sorted({r["subject"] for r in ranges if r["sha256"] == row["sha256"]})}
                       for row in unique.values()]}


def _present_ranges(manifest: dict, cache: Path | None) -> dict:
    present, missing = [], []
    if cache is None:
        for row in manifest["unique"]:
            missing.append(row["sha256"])
    else:
        assay.require(cache.is_dir() and not cache.is_symlink(), "The supplied range cache is not a directory")
        for row in manifest["unique"]:
            path = cache / row["sha256"]
            if path.is_file() and not path.is_symlink() and path.stat().st_size == row["bytes"] \
                    and _sha_file(path) == row["sha256"]:
                present.append(row["sha256"])
            else:
                missing.append(row["sha256"])
    return {"cache": str(cache) if cache is not None else None,
            "present": len(present), "missing": len(missing),
            "present_sha256": present, "missing_sha256": missing}


def run_mouse(row: dict, spans: list, horizons, root: Path) -> dict:
    subject = row["subject"]
    files, sidecars = _verified_sidecars(row, root)
    wheel_t = np.load(files["wheel_t"], allow_pickle=False)
    wheel_x = np.load(files["wheel_x"], allow_pickle=False)
    t, x = assay._wheel(wheel_t, wheel_x)
    bpod = np.load(files["bpod"], allow_pickle=False)
    assay.require(bpod.ndim == 2 and bpod.shape[1] == 2 and np.isfinite(bpod).all()
                  and bool(np.all(np.diff(bpod[:, 0]) >= 0)), "Bpod intervals are malformed")
    fs, knots = intake._knots(files)
    trials = m0._read_trials(files["trial"])
    base = contract.pinned_json(M0)
    observed = m0._bpod_alignment(trials["intervals_0"], bpod, base["clock_gate"])
    archived_bpod = row["bpod"]
    assay.require(observed["bpod_pass"] is True and observed["bpod_rows"] == archived_bpod["bpod_rows"]
                  and abs(observed["bpod_rate"] - archived_bpod["bpod_rate"]) <= 1e-12
                  and abs(observed["bpod_p95_s"] - archived_bpod["bpod_p95_s"]) <= 1e-9,
                  f"Bpod alignment no longer reproduces the archive for {subject}")
    anchors = row["ap_anchor_span_s"]
    sync_match = bool(np.isclose(knots[0, 1], anchors[0], rtol=0.0, atol=1e-12)
                      and np.isclose(knots[-1, 1], anchors[-1], rtol=0.0, atol=1e-12))
    assay.require(sync_match, f"Sync anchor span differs from the archive for {subject}")

    fit_span, cal_span, eval_span = (list(map(int, span)) for span in spans)
    assay.require(fit_span[1] - fit_span[0] == cal_span[1] - cal_span[0] == eval_span[1] - eval_span[0] == 180
                  and fit_span[1] + 60 == cal_span[0] and cal_span[1] == eval_span[0],
                  "Frozen phase geometry changed")
    stream = {"wheel_t": t, "wheel_x": x, "trials": trials}
    fit_stream = assay.clip_stream(stream, fit_span[0], fit_span[1])
    support_stream = assay.clip_stream(stream, cal_span[0], eval_span[1])
    fit_origins = fit_span[0] + np.arange(39, 151, dtype=np.float64)
    eval_origins = eval_span[0] + np.arange(0, 151, dtype=np.float64)
    coverage = _phase_coverage(t, x, trials, [fit_span, cal_span, eval_span], base["clock_gate"])
    archived_coverage = row["selected"]["behavior_coverage"]
    observed_coverage = [{key: row[key] for key in ("complete_trials", "wheel_coverage_pass", "task_coverage_pass")}
                         for row in coverage]
    assay.require(observed_coverage == archived_coverage,
                  f"Observed wheel/trial coverage differs from the archived admission for {subject}")
    assay.require(row["selected"]["ap_anchors_cover"] is True,
                  f"The archived AP anchor coverage gate is not true for {subject}")

    horizons_out = {}
    for horizon in horizons:
        result = assay.evaluate_horizon(fit_stream, support_stream, fit_stream["trials"],
                                        support_stream["trials"], fit_origins, eval_origins, horizon)
        result["fit_target_sha256"] = _array_sha(result.pop("fit_targets"))
        result["eval_target_sha256"] = _array_sha(result.pop("eval_targets"))
        result["target_audit"] = {
            "fit": _target_audit(fit_stream["wheel_t"], fit_stream["wheel_x"], fit_origins, horizon),
            "eval": _target_audit(support_stream["wheel_t"], support_stream["wheel_x"], eval_origins, horizon),
        }
        result["feature_audit"] = {
            "fit": _feature_audit(fit_stream["wheel_t"], fit_stream["wheel_x"], fit_origins),
            "eval": _feature_audit(support_stream["wheel_t"], support_stream["wheel_x"], eval_origins),
        }
        horizons_out[str(horizon)] = result

    return {"subject": subject, "eid": row["eid"], "pid": row["pid"], "lab": row["lab"],
            "engineering_pass": True, "spans_s_half_open": [fit_span, cal_span, eval_span],
            "sidecars": sidecars, "bpod": {"observed": observed, "archived": archived_bpod,
                                           "recomputed_exact_tolerance": {"rate": 1e-12, "p95_s": 1e-9}},
            "ap": {"archived": row["ap"], "sync_anchor_match": sync_match,
                   "fs_hz": float(fs), "sync_rows": int(len(knots)),
                   "note": "the wheel-only stage cannot recompute the full AP spike map without the archived spike bytes"},
            "wheel": {"samples": int(len(t)), "first_s": float(t[0]), "last_s": float(t[-1]),
                      "median_step_s": float(np.median(np.diff(t))), "max_gap_s": float(np.max(np.diff(t)))},
            "coverage": coverage,
            "coverage_matches_archived_admission": True,
            "horizons": horizons_out}


def _pooled(animals: list[dict], horizons) -> dict:
    pooled = {}
    for horizon in horizons:
        key = str(horizon)
        arms = ("behavior_only", "fit_target_mean", "persistence")
        mse = {arm: [a["horizons"][key]["scores"][arm]["mse"] for a in animals] for arm in arms}
        means = {arm: float(np.mean(values)) for arm, values in mse.items()}
        pooled[key] = {
            "horizon_ms": horizon,
            "n_mice": len(animals),
            "equal_mouse_mean_mse": means,
            "paired_vs_behavior_only": {arm: assay.paired_stats(mse["behavior_only"], mse[arm])
                                        for arm in ("fit_target_mean", "persistence")},
            "per_mouse_mse": {arm: {a["subject"]: mse[arm][i] for i, a in enumerate(animals)} for arm in arms},
        }
    return pooled


def main() -> None:
    cfg = contract.pinned_json(PROTOCOL)
    base = contract.pinned_json(M0)
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import pyarrow
        runtime["pyarrow"] = pyarrow.__version__
    except ImportError:
        runtime["pyarrow"] = None
    locked = cfg["runtime"]["neural"]
    assay.require(runtime["python"] == locked["python"] and runtime["numpy"] == locked["numpy"]
                  and runtime["pyarrow"] == locked["pyarrow"],
                  f"Run under the locked interpreter: uv run --offline --no-project --python {locked['python']} "
                  f"--with numpy=={locked['numpy']} --with pyarrow=={locked['pyarrow']} python -m "
                  "experiments.magi_hg_round.pi3_ibl_local")
    for rel, digest in cfg["scope"]["code_sha256"].items():
        assay.require(_sha_file(contract.ROOT / rel) == digest, f"Frozen dependency changed: {rel}")
    for pin in cfg["scope"]["parents"].values():
        contract.pinned_json(pin)
    split_pin = cfg["scope"]["parents"]["short_split"]
    split = contract.pinned_json(split_pin)
    causal = contract.pinned_json(cfg["scope"]["parents"]["causal_result"])
    cohort = cfg["cohort_order"]
    assay.require(split["schema"] == "magi_hg.m3_ibl.short_replication.split.v1"
                  and split["subjects"] == cohort and split["event_rows_opened"] == 0
                  and split["protocol"] == cfg["scope"]["parents"]["short_protocol"],
                  "The archived split does not reconcile with the PI3 protocol")
    selected = [row for row in split["screened"] if row["disposition"] == "eligible"]
    assay.require([row["subject"] for row in selected] == cohort, "The eligible split roster changed")
    manifest = _neural_manifest(causal, cohort)

    out = contract.ROOT / cfg["artifacts"]["local_result"]
    assay.require(not out.exists() and not out.is_symlink(), "The PI3 local artifact cannot be overwritten")
    cache = Path(os.path.expanduser(cfg["data_access"]["local_sidecar_cache"]))
    assay.require(cache.is_dir() and not cache.is_symlink(), "The pinned sidecar cache is missing")

    animals = [run_mouse(row, row["selected"]["windows_s_half_open"],
                         cfg["assay"]["horizons_ms"], cache) for row in selected]
    pooled = _pooled(animals, cfg["assay"]["horizons_ms"])
    support = {
        "candidate_fit_origins": int(cfg["information"]["fit_neural_paired_origins_s_inclusive"][1]
                                     - cfg["information"]["fit_neural_paired_origins_s_inclusive"][0] + 1),
        "candidate_eval_origins": int(cfg["information"]["evaluation_origins_s_inclusive"][1]
                                      - cfg["information"]["evaluation_origins_s_inclusive"][0] + 1),
        "fit_rows_used": {a["subject"]: a["horizons"][str(cfg["assay"]["primary_horizon_ms"])]["diagnostics"]["fit_rows"]
                          for a in animals},
        "eval_rows_used": {a["subject"]: a["horizons"][str(cfg["assay"]["primary_horizon_ms"])]["diagnostics"]["eval_rows"]
                           for a in animals},
        "fit_target_missing": {a["subject"]: a["horizons"][str(cfg["assay"]["primary_horizon_ms"])]["diagnostics"]["fit_target_missing"]
                               for a in animals},
        "eval_target_missing": {a["subject"]: a["horizons"][str(cfg["assay"]["primary_horizon_ms"])]["diagnostics"]["eval_target_missing"]
                                for a in animals},
        "rule": "the 112 paired fit origins are the candidate set; rows without a target are dropped from every arm and counted under the frozen same-rows rule, exactly as the protocol requires. The floor is therefore reported on candidate origins plus the used-row counts, not as an impossible requirement that every candidate has a recorded target.",
        "eval_floor_met": all(a["horizons"][str(cfg["assay"]["primary_horizon_ms"])]["diagnostics"]["eval_rows"]
                              >= cfg["decision"]["support_floor"]["paired_evaluation_origins"] for a in animals),
    }
    admission = _present_ranges(manifest, None)
    result = {
        "schema": "magi_hg.pi3_ibl.local.result.v1",
        "protocol": PROTOCOL,
        "supersedes": cfg["supersedes"],
        "sources": cfg["scope"]["parents"],
        "runner_sha256": {rel: _sha_file(contract.ROOT / rel) for rel in
                          ("experiments/magi_hg_round/pi3_ibl_assay.py",
                           "experiments/magi_hg_round/pi3_ibl_local.py")},
        "runtime": runtime,
        "cohort_order": cohort,
        "primary_horizon_ms": cfg["assay"]["primary_horizon_ms"],
        "support_floor": support,
        "animals": animals,
        "pooled": pooled,
        "neural_admission": {
            "network_gets": 0,
            "spike_bytes_read": 0,
            "manifest": {key: manifest[key] for key in ("ranges", "unique_sha256", "bytes", "per_subject_ranges")},
            "local_range_cache": admission,
            "unique_manifest": manifest["unique"],
            "status": "blocked_missing_local_verified_ranges",
            "reason": f'{admission["missing"]}/{manifest["unique_sha256"]} unique pinned range files are absent; '
                      "no network is permitted and no spike byte was read",
            "neural_runner": "experiments/magi_hg_round/pi3_ibl_neural.py --enable-frozen-ranges --range-cache DIR",
            "expected_file_name": "the lowercase SHA-256 of the exact range body, with no extension",
        },
        "verdict": {
            "behavior_stage": "complete_wheel_plus_task",
            "six_engineering_complete": bool(len(animals) == 6 and all(a["engineering_pass"] for a in animals)),
            "primary_neural_supported": None,
            "neural_status": "indeterminate_blocked_missing_locked_ranges",
            "scored": False, "promotion": "none",
            "claim": "wheel+task behavior baseline only; no neural arm was run and no primary neural verdict exists",
        },
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PI3 local] behavior_stage=complete neural_missing={admission['missing']} "
          f"primary_5s_mean={pooled[str(cfg['assay']['primary_horizon_ms'])]['equal_mouse_mean_mse']} ({out.name})")


if __name__ == "__main__":
    main()
