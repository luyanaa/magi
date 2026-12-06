"""CLI for the shared baseline P-policy layer.

Commands are limited to the fixed shared layer: verifying the frozen design and
inputs, enumerating the out-of-fold baseline coverage, a synthetic smoke run that
exercises the same numeric path without touching real data, and a capture that
proves the smoke command end to end (argv, cwd, environment, stdout, stderr,
exit code, current code hashes).  The residual cards add their own commands once
their protocols are released.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from experiments.toyoshima_residual_cards import baseline

HERE = baseline.HERE
RECEIPTS = baseline.RECEIPTS
THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, payload: Any, *, overwrite: bool) -> str:
    return baseline.old_data.write_create_only(Path(path), payload, overwrite=overwrite)


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "thread_env": {key: str(os.environ.get(key)) for key in THREAD_KEYS},
        "dont_write_bytecode": bool(sys.dont_write_bytecode),
    }


def _code_hashes() -> dict[str, str]:
    return {
        "baseline.py": baseline.selector_code_sha256(),
        "runner.py": baseline.old_data.sha256_file(Path(__file__)),
        "synthetic.py": baseline.old_data.sha256_file(HERE / "synthetic.py"),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the frozen design and every input file; write no fit artifacts."""
    started = time.perf_counter()
    protocol = baseline.old_runner._protocol()
    design = baseline.old_data.verify_frozen_design(protocol)
    receipt = baseline.old_data.verify_inputs(protocol)
    code = baseline.verify_pure_identity()
    payload = {
        "schema": "toyoshima_residual_cards_design_and_inputs_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "design": design,
        "signals": [
            {"record_id": row["record_id"], "actual_sha256": row["actual_sha256"],
             "matched": bool(row["matched"])}
            for row in receipt["signals"]
        ],
        "labels": [
            {"record_id": row["record_id"], "actual_sha256": row["actual_sha256"],
             "matched": bool(row["matched"]), "line_count": row["line_count"]}
            for row in receipt["labels"]
        ],
        "initial_receipt": {
            "schema": receipt["schema"],
            "status": receipt["status"],
            "signal_file_count": receipt["signal_file_count"],
            "label_file_count": receipt["label_file_count"],
        },
        "pure_code_identity": code,
        "pure_input_identity": baseline.PURE_INPUT_IDENTITY,
        "note": "verification only; no fit, no score, no cache write.",
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "design_and_inputs.json"
    sha = _write(path, payload, overwrite=args.overwrite)
    return {
        "stage": "check",
        "receipt": str(path),
        "receipt_sha256": sha,
        "signals": len(payload["signals"]),
        "labels": len(payload["labels"]),
        "runtime_seconds": time.perf_counter() - started,
    }


def cmd_jobs(args: argparse.Namespace) -> dict[str, Any]:
    """Enumerate the shared OOF baseline coverage; performs no fit."""
    started = time.perf_counter()
    dataset = baseline.load_dataset()
    cache = baseline.CompositeCache()
    coverage = baseline.baseline_coverage(dataset, cache)
    payload = {
        "schema": "toyoshima_residual_cards_baseline_plan_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "input_identity": dataset["input_identity"],
        "code_identity": baseline.PURE_CODE_IDENTITY,
        "selector_code_sha256": baseline.selector_code_sha256(),
        "grid": {
            "rho": list(baseline.old_data.RHO_GRID),
            "eta": list(baseline.old_data.ETA_GRID),
            "cells": len(baseline.P_CELLS),
            "seeds": list(baseline.old_data.GMM_SEEDS),
            "components": baseline.old_data.K_COMPONENTS,
        },
        "coverage": coverage,
        "cache_stats": dict(cache.stats),
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "baseline_plan.json"
    sha = _write(path, payload, overwrite=args.overwrite)
    return {
        "stage": "jobs",
        "receipt": str(path),
        "receipt_sha256": sha,
        "grid_cells": coverage["grid_cells"],
        "by_pool_size": coverage["by_pool_size"],
        "cached_legacy": coverage["cached_legacy"],
        "cached_new": coverage["cached_new"],
        "missing": coverage["missing"],
        "runtime_seconds": time.perf_counter() - started,
    }


def _support_summary(oof: dict[str, Any]) -> dict[str, Any]:
    return {
        animal: {
            "required_rows": int(entry["required_rows"]),
            "usable_rows": int(entry["indices"].size),
            "invalid_rows": len(entry["invalid_rows"]),
            "unavailable_labels": int(
                (~np.asarray(entry["target_available"], dtype=bool)).sum()),
            "baseline_pool_animals": list(entry["baseline_pool_animals"]),
            "selected": entry["baseline_selected"],
        }
        for animal, entry in oof["animals"].items()
    }


def cmd_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Synthetic end-to-end check of the shared layer; no real data, no held score."""
    started = time.perf_counter()
    from experiments.toyoshima_residual_cards import synthetic

    dataset = synthetic.dataset(per_an=5, windows=10)
    pool = synthetic.animals(dataset, "0")
    policy_animals = pool[:4]
    with tempfile.TemporaryDirectory(prefix="residual_cards_smoke_") as tmp:
        root = Path(tmp)
        cache = baseline.CompositeCache(
            root=root / "cache", legacy_root=root / "legacy", allow_legacy=True)
        policy = baseline.select(dataset, "0", policy_animals, cache)
        oof = baseline.oof_baseline(dataset, "0", pool, cache)
        repeat = baseline.select(dataset, "0", policy_animals, cache)
        coverage = baseline.baseline_coverage(dataset, cache)
        legacy_files = _listing(root / "legacy")
        new_files = _listing(root / "cache")
        first_stats = dict(cache.stats)

    rows = oof["rows"]
    summary = {
        "schema": "toyoshima_residual_cards_synthetic_smoke_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "synthetic": {
            "animals_per_stratum": 5,
            "windows": 10,
            "rows_per_record": 4,
            "pool_animals": pool,
        },
        "policy": {
            "status": policy["status"],
            "pool_animals": policy["pool_animals"],
            "pool_kind": policy["pool_kind"],
            "folds": len(policy["folds"]),
            "selected": policy["selection"]["selected"],
            "refit_status": policy["refit_status"],
            "refit_key": (policy["refit_job"] or {}).get("key"),
            "training_rows": policy["training_rows"],
            "policy_identity": policy["policy_identity"],
            "selector_code_sha256": policy["selector_code_sha256"],
        },
        "oof": {
            "status": oof["status"],
            "complete": oof["complete"],
            "usable_for_training": oof["usable_for_training"],
            "animals": sorted(oof["animals"]),
            "failures": oof["failures"],
            "identity": oof["identity"],
            "stack_rows": None if rows is None else int(rows["indices"].size),
            "support": _support_summary(oof),
        },
        "determinism": {
            "repeat_identity_equal": repeat["policy_identity"] == policy["policy_identity"],
            "repeat_refit_key_equal": (repeat["refit_job"] or {}).get("key")
            == (policy["refit_job"] or {}).get("key"),
            "cache_stats": first_stats,
        },
        "coverage_probe": {
            "grid_cells": coverage["grid_cells"],
            "by_pool_size": coverage["by_pool_size"],
        },
        "boundary": {
            "legacy_files": legacy_files,
            "new_cache_files": len(new_files),
            "cache_root_outside_repo": True,
        },
        "code_sha256": _code_hashes(),
        "runtime_seconds": time.perf_counter() - started,
        "note": "synthetic only; no real fit, no held-out score.",
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "synthetic_smoke_inner.json"
    sha = _write(path, summary, overwrite=args.overwrite)
    return {
        "stage": "smoke",
        "receipt": str(path),
        "receipt_sha256": sha,
        "policy_status": summary["policy"]["status"],
        "selected": summary["policy"]["selected"],
        "oof_complete": summary["oof"]["complete"],
        "stack_rows": summary["oof"]["stack_rows"],
        "repeat_identity_equal": summary["determinism"]["repeat_identity_equal"],
        "grid_cells": summary["coverage_probe"]["grid_cells"],
        "runtime_seconds": summary["runtime_seconds"],
    }


def _listing(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(path.relative_to(root)) for path in root.rglob("*")
                  if path.is_file())


def cmd_smoke_capture(args: argparse.Namespace) -> dict[str, Any]:
    """Run the smoke command as a subprocess and record the full command proof."""
    inner = (Path(args.inner_receipt) if args.inner_receipt
             else RECEIPTS / "synthetic_smoke_inner.json")
    capture = (Path(args.receipt) if args.receipt
               else RECEIPTS / "synthetic_smoke_capture.json")
    cwd = baseline.ROOT
    argv = [
        sys.executable, "-B", "-m",
        "experiments.toyoshima_residual_cards.runner", "smoke",
        "--receipt", str(inner), "--overwrite",
    ]
    overrides = {key: "1" for key in THREAD_KEYS}
    overrides["PYTHONDONTWRITEBYTECODE"] = "1"
    environment = dict(os.environ)
    environment.update(overrides)
    started = time.perf_counter()
    completed = subprocess.run(
        argv, cwd=str(cwd), env=environment,
        capture_output=True, text=True, check=False)
    runtime = time.perf_counter() - started
    inner_exists = inner.is_file()
    payload = {
        "schema": "toyoshima_residual_cards_synthetic_smoke_capture_v1",
        "created_utc": _utc_now(),
        "argv": argv,
        "sys_executable": sys.executable,
        "cwd": str(cwd),
        "environment": {
            "overrides": overrides,
            "inherited_from_parent": True,
            "note": "the child inherited every non-listed variable unchanged",
        },
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "exit_code": int(completed.returncode),
        "runtime_seconds": runtime,
        "code_sha256": _code_hashes(),
        "inner_receipt": {
            "path": str(inner),
            "exists": inner_exists,
            "sha256": (baseline.old_data.sha256_file(inner) if inner_exists else None),
            "bytes": (inner.stat().st_size if inner_exists else None),
        },
        "note": "command proof for the synthetic smoke; no real fit, no held score.",
    }
    sha = _write(capture, payload, overwrite=args.overwrite)
    return {
        "stage": "smoke-capture",
        "receipt": str(capture),
        "receipt_sha256": sha,
        "exit_code": int(completed.returncode),
        "inner_receipt_sha256": payload["inner_receipt"]["sha256"],
        "runtime_seconds": runtime,
    }




# ---------------------------------------------------------------------------
# H_mean card commands
# ---------------------------------------------------------------------------


def _mean_modules() -> Any:
    from experiments.toyoshima_residual_cards.mean import run as mean_run
    return mean_run


def cmd_mean_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Enumerate the H_mean job plan from the verified dataset; no fit."""
    started = time.perf_counter()
    mean_run = _mean_modules()
    dataset = baseline.load_dataset()
    cache = baseline.CompositeCache()
    job_plan = mean_run.plan(dataset, cache)
    payload = {
        "schema": "toyoshima_residual_cards_mean_plan_receipt_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "design": job_plan["design"],
        "prior_results_sha256": job_plan["prior_results_sha256"],
        "input_identity": dataset.get("input_identity"),
        "lambda": job_plan["lambda"],
        "counts": job_plan["counts"],
        "cell_presence": job_plan["cell_presence"],
        "units": job_plan["units"],
        "cells": job_plan["cells"],
        "not_performed": job_plan["not_performed"],
        "note": "no fit, no prediction, no held-target score",
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "mean_plan.json"
    sha = _write(path, payload, overwrite=args.overwrite)
    return {
        "stage": "mean-plan",
        "receipt": str(path),
        "receipt_sha256": sha,
        "counts": job_plan["counts"],
        "cell_presence": job_plan["cell_presence"],
        "runtime_seconds": time.perf_counter() - started,
    }


def cmd_mean(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the frozen H_mean card. Requires Main's explicit release."""
    if not args.execute:
        raise SystemExit(
            "refusing to run the real H_mean card without --execute "
            "(Main release plus the Gate 1 numerical audit are required)")
    started = time.perf_counter()
    mean_run = _mean_modules()
    dataset = baseline.load_dataset()
    cache = baseline.CompositeCache()
    outcome = mean_run.run(dataset, cache)
    results = outcome["results"]
    results = dict(results)
    results["argv"] = list(sys.argv)
    results["environment"] = _environment()
    results["created_utc"] = _utc_now()
    results["code_sha256"] = {
        "baseline.py": baseline.selector_code_sha256(),
        "runner.py": baseline.old_data.sha256_file(Path(__file__)),
        "synthetic.py": baseline.old_data.sha256_file(HERE / "synthetic.py"),
        "mean/model.py": baseline.old_data.sha256_file(HERE / "mean" / "model.py"),
        "mean/run.py": baseline.old_data.sha256_file(HERE / "mean" / "run.py"),
    }
    results_path = Path(args.receipt) if args.receipt else mean_run.RESULTS_PATH
    results_sha = _write(results_path, results, overwrite=args.overwrite)
    selection = dict(outcome["selection"])
    selection["created_utc"] = results["created_utc"]
    selection["argv"] = list(sys.argv)
    selection_path = (Path(args.selection) if getattr(args, "selection", None)
                      else mean_run.SELECTION_PATH)
    selection_sha = _write(selection_path, selection, overwrite=args.overwrite)
    execution = {
        "schema": "toyoshima_residual_cards_mean_execution_v1",
        "created_utc": results["created_utc"],
        "argv": list(sys.argv),
        "environment": _environment(),
        "exit_status": "completed" if results["status"] == "completed" else "incomplete",
        "wall_seconds": time.perf_counter() - started,
        "results": {"path": str(results_path), "sha256": results_sha},
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "counts": results["counts"],
        "contrasts": results["contrasts"],
        "cache_stats": outcome["cache_stats"],
    }
    execution_path = RECEIPTS / "mean_execution.json"
    execution_sha = _write(execution_path, execution, overwrite=args.overwrite)
    return {
        "stage": "mean",
        "results": str(results_path),
        "results_sha256": results_sha,
        "selection": str(selection_path),
        "selection_sha256": selection_sha,
        "execution_receipt": str(execution_path),
        "execution_receipt_sha256": execution_sha,
        "status": results["status"],
        "contrasts": results["contrasts"],
        "runtime_seconds": time.perf_counter() - started,
    }


def _mean_smoke_summary(mode: str, outcome: Mapping[str, Any],
                        dataset: Mapping[str, Any]) -> dict[str, Any]:
    results = outcome["results"]
    units = results["unit_status"]
    stack_totals = {
        unit: entry.get("stack", {}).get("per_animal_weight_totals", {})
        for unit, entry in units.items()
    }
    balanced = {}
    for unit, totals in stack_totals.items():
        values = [round(float(bucket["weight"]), 12) for bucket in totals.values()]
        balanced[unit] = bool(values) and (max(values) - min(values) <= 1e-9)
    arm_shapes = {
        unit: {arm: [len(model["coefficients"]), len(model["coefficients"][0])]
               for arm, model in entry.get("ridge", {}).items()}
        for unit, entry in units.items()
    }
    scored_rows = [row for row in results["rows"] if row["status"] == "scored"]
    contrasts = results["contrasts"]
    contrast_summary = {
        name: {
            "value": contrasts[name]["value"],
            "status": contrasts[name]["status"],
            "rows": contrasts[name]["rows"],
            "missing_rows": contrasts[name]["missing_rows"],
        }
        for name in ("delta_mean_vs_P", "delta_mean_d_vs_B", "delta_mean_B_vs_P")
    }
    none_coordinates = sum(
        1 for row in results["rows"]
        if isinstance(row.get("Y"), list) and any(value is None for value in row["Y"]))
    predicted_rows = sum(
        1 for row in results["rows"]
        if row.get("m_P") is not None)
    return {
        "mode": mode,
        "status": results["status"],
        "counts": results["counts"],
        "contrasts": contrasts,
        "contrast_summary": contrast_summary,
        "rows_with_baseline_prediction": predicted_rows,
        "rows_with_none_label_coordinates": none_coordinates,
        "row_status_counts": results["row_status_counts"],
        "unit_statuses": {unit: entry["status"] for unit, entry in units.items()},
        "unit_reasons": {unit: entry["reasons"] for unit, entry in units.items()
                         if entry["reasons"]},
        "ridge_shapes": arm_shapes,
        "source_weight_balanced": balanced,
        "scored_rows_with_three_models": sum(
            1 for row in scored_rows
            if all(row.get(f"mse_{name}") is not None
                   for name in ("P", "B", "Bd"))),
        "scored_rows_with_one_arm": sum(
            1 for row in results["rows"]
            if row["status"] == "scored_partial"),
        "rows": len(results["rows"]),
        "registered_rows": len(dataset["rows"]),
        "record_ledger": results["record_ledger"],
        "animal_summary": results["animal_summary"],
        "selection_summary": {
            "policy_count": outcome["selection"]["policy_count"],
            "fold_count": outcome["selection"]["fold_count"],
            "cell_key_count": outcome["selection"]["cell_key_count"],
        },
        "selected_cells": {
            identity: {
                "anesthesia": policy["anesthesia"],
                "pool_animals": policy["pool_animals"],
                "selected": policy["selection"]["selected"],
                "status": policy["status"],
                "refit_status": policy["refit"]["status"],
            }
            for identity, policy in outcome["selection"]["policies"].items()
        },
        "cache_stats": outcome["cache_stats"],
    }


def cmd_mean_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Synthetic end-to-end H_mean check: source OOF, both arms, missing path."""
    started = time.perf_counter()
    from experiments.toyoshima_residual_cards import synthetic
    from experiments.toyoshima_residual_cards.mean import run as mean_run

    synthetic_kwargs = {"per_an": 6, "windows": 10, "strata": ("0",)}
    complete_dataset = synthetic.dataset(**synthetic_kwargs)
    with tempfile.TemporaryDirectory(prefix="residual_cards_mean_smoke_") as tmp:
        root = Path(tmp)
        cache = baseline.CompositeCache(
            root=root / "cache", legacy_root=root / "legacy", allow_legacy=True)
        complete = mean_run.run(
            complete_dataset, cache,
            baseline_provider=synthetic.mean_outer_baseline)
        complete_stats = dict(cache.stats)
        broken_dataset = synthetic.dataset(**synthetic_kwargs)
        animals = synthetic.animals(broken_dataset, "0")
        # A genuinely non-finite stored window: the target label of origin 7
        # becomes NaN Y and origins 8, 9 lose their observable prefix.
        synthetic.corrupt_window(broken_dataset, animals[1], 7)
        incomplete = mean_run.run(
            broken_dataset, cache,
            baseline_provider=synthetic.mean_outer_baseline)
        incomplete_stats = dict(cache.stats)
        legacy_files = _listing(root / "legacy")
        new_files = _listing(root / "cache")
    payload = {
        "schema": "toyoshima_residual_cards_mean_smoke_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "synthetic": {
            "per_an": 6,
            "windows": 10,
            "strata": ["0"],
            "rows": len(complete_dataset["rows"]),
            "note": "the synthetic baseline provider fits Ppolicy(S); the real card loads the prior selected model",
        },
        "complete": _mean_smoke_summary("complete", complete, complete_dataset),
        "incomplete": _mean_smoke_summary("missing_label", incomplete, broken_dataset),
        "boundary": {
            "legacy_files": legacy_files,
            "new_cache_files": len(new_files),
            "cache_root_outside_repo": True,
        },
        "cache_stats": {"complete": complete_stats, "with_missing_label": incomplete_stats},
        "code_sha256": {
            "baseline.py": baseline.selector_code_sha256(),
            "mean/model.py": baseline.old_data.sha256_file(HERE / "mean" / "model.py"),
            "mean/run.py": baseline.old_data.sha256_file(HERE / "mean" / "run.py"),
            "synthetic.py": baseline.old_data.sha256_file(HERE / "synthetic.py"),
        },
        "runtime_seconds": time.perf_counter() - started,
        "note": "synthetic only; no real fit and no held-target score",
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "mean_smoke_inner.json"
    sha = _write(path, payload, overwrite=args.overwrite)
    return {
        "stage": "mean-smoke",
        "receipt": str(path),
        "receipt_sha256": sha,
        "complete_status": payload["complete"]["status"],
        "complete_contrasts": payload["complete"]["contrast_summary"],
        "incomplete_status": payload["incomplete"]["status"],
        "incomplete_contrast_status": payload["incomplete"]["contrast_summary"],
        "incomplete_reasons": payload["incomplete"]["contrasts"]["reasons"],
        "incomplete_weight_sum": payload["incomplete"]["contrasts"]["weight_sum"],
        "incomplete_none_label_rows": payload["incomplete"]["rows_with_none_label_coordinates"],
        "rows": payload["complete"]["rows"],
        "runtime_seconds": payload["runtime_seconds"],
    }


def cmd_verification(args: argparse.Namespace) -> dict[str, Any]:
    """Capture the pytest suite, the synthetic smoke and the read-only audit."""
    started = time.perf_counter()
    mean_run = _mean_modules()
    cwd = str(baseline.ROOT)
    overrides = {key: "1" for key in THREAD_KEYS}
    overrides["PYTHONDONTWRITEBYTECODE"] = "1"
    environment = dict(os.environ)
    environment.update(overrides)
    pytest_argv = [
        sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q",
        "experiments/toyoshima_residual_cards",
    ]
    pytest_started = time.perf_counter()
    pytest_run = subprocess.run(pytest_argv, cwd=cwd, env=environment,
                                capture_output=True, text=True, check=False)
    pytest_runtime = time.perf_counter() - pytest_started
    match = re.search(r"(\d+) passed", pytest_run.stdout)
    passed = int(match.group(1)) if match else None
    smoke_inner = RECEIPTS / "mean_smoke_inner.json"
    smoke_argv = [
        sys.executable, "-B", "-m", "experiments.toyoshima_residual_cards.runner",
        "mean-smoke", "--receipt", str(smoke_inner), "--overwrite",
    ]
    smoke_started = time.perf_counter()
    smoke_run = subprocess.run(smoke_argv, cwd=cwd, env=environment,
                               capture_output=True, text=True, check=False)
    smoke_runtime = time.perf_counter() - smoke_started
    audit_started = time.perf_counter()
    audit: dict[str, Any]
    try:
        dataset = baseline.load_dataset()
        audit = mean_run.verify_prior_baselines(dataset)
    except Exception as error:  # the audit result is recorded, not hidden
        audit = {"status": "failed", "error_type": type(error).__name__,
                 "message": str(error)}
    audit_runtime = time.perf_counter() - audit_started
    payload = {
        "schema": "toyoshima_residual_cards_mean_implementation_verification_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "cwd": cwd,
        "environment": {"overrides": overrides, "inherited_from_parent": True},
        "runs": [
            {"name": "pytest", "argv": pytest_argv, "exit_code": pytest_run.returncode,
             "runtime_seconds": pytest_runtime, "stdout": pytest_run.stdout,
             "stderr": pytest_run.stderr},
            {"name": "mean-smoke", "argv": smoke_argv, "exit_code": smoke_run.returncode,
             "runtime_seconds": smoke_runtime, "stdout": smoke_run.stdout,
             "stderr": smoke_run.stderr},
        ],
        "pytest": {"passed_count": passed, "exit_code": pytest_run.returncode},
        "smoke_receipt": {
            "path": str(smoke_inner),
            "sha256": (baseline.old_data.sha256_file(smoke_inner)
                       if smoke_inner.is_file() else None),
            "bytes": smoke_inner.stat().st_size if smoke_inner.is_file() else None,
        },
        "prior_baseline_audit": audit,
        "code_sha256": {
            "baseline.py": baseline.selector_code_sha256(),
            "runner.py": baseline.old_data.sha256_file(Path(__file__)),
            "synthetic.py": baseline.old_data.sha256_file(HERE / "synthetic.py"),
            "mean/model.py": baseline.old_data.sha256_file(HERE / "mean" / "model.py"),
            "mean/run.py": baseline.old_data.sha256_file(HERE / "mean" / "run.py"),
        },
        "design": mean_run.design_fingerprints(),
        "runtime_seconds": time.perf_counter() - started,
        "note": "implementation gate evidence; no real fit and no held-target score",
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "mean_implementation_verification.json"
    sha = _write(path, payload, overwrite=args.overwrite)
    failed = (pytest_run.returncode != 0 or smoke_run.returncode != 0
              or audit.get("status") != "verified")
    return {
        "stage": "verification",
        "receipt": str(path),
        "receipt_sha256": sha,
        "pytest_passed": passed,
        "pytest_exit_code": pytest_run.returncode,
        "smoke_exit_code": smoke_run.returncode,
        "smoke_receipt_sha256": payload["smoke_receipt"]["sha256"],
        "prior_baseline_units_verified": audit.get("verified_units"),
        "prior_baseline_unit_count": audit.get("unit_count"),
        "exit_code": 1 if failed else 0,
        "runtime_seconds": payload["runtime_seconds"],
    }


def _shape_modules() -> Any:
    from experiments.toyoshima_residual_cards.shape import run as shape_run
    return shape_run


def _shape_code_hashes() -> dict[str, Any]:
    shape_dir = HERE / "shape"
    return {
        "baseline.py": baseline.selector_code_sha256(),
        "runner.py": baseline.old_data.sha256_file(Path(__file__)),
        "shape/model.py": baseline.old_data.sha256_file(shape_dir / "model.py"),
        "shape/run.py": baseline.old_data.sha256_file(shape_dir / "run.py"),
        "shape/protocol.json": baseline.old_data.sha256_file(
            shape_dir / "protocol.json"),
        "shape/EXPERIMENT_CARD.zh-CN.md": baseline.old_data.sha256_file(
            shape_dir / "EXPERIMENT_CARD.zh-CN.md"),
        "freeze_manifest.json": baseline.old_data.sha256_file(
            HERE / "freeze_manifest.json"),
        "mean/model.py": baseline.old_data.sha256_file(HERE / "mean" / "model.py"),
        "mean/run.py": baseline.old_data.sha256_file(HERE / "mean" / "run.py"),
        "synthetic.py": baseline.old_data.sha256_file(HERE / "synthetic.py"),
        "old_pure_fit_code_identity": dict(baseline.PURE_CODE_IDENTITY),
    }


def cmd_shape_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Enumerate exact H_shape jobs and source records without fitting/scoring."""
    started = time.perf_counter()
    shape_run = _shape_modules()
    dataset = baseline.load_dataset()
    planned = shape_run.plan(dataset)
    payload = {
        "schema": "toyoshima_residual_cards_shape_plan_receipt_v1",
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "code_sha256": _shape_code_hashes(),
        "counts": planned["counts"],
        "plan": planned,
        "runtime_seconds": time.perf_counter() - started,
        "note": "No new H_shape fit, prediction, or held-target score was performed.",
    }
    path = Path(args.receipt) if args.receipt else RECEIPTS / "shape_plan.json"
    sha = _write(path, payload, overwrite=args.overwrite)
    return {
        "stage": "shape-plan",
        "receipt": str(path),
        "receipt_sha256": sha,
        "counts": planned["counts"],
        "new_real_shape_fits": 0,
        "new_real_target_scores": 0,
        "runtime_seconds": payload["runtime_seconds"],
    }


def _shape_smoke_checks() -> dict[str, Any]:
    """Actual synthetic source/forecast/score path, never real-cohort data."""
    from experiments.toyoshima_residual_cards import synthetic
    from experiments.toyoshima_residual_cards.mean.run import PolicyMemo
    from experiments.toyoshima_residual_cards.shape import model as shape_model

    shape_run = _shape_modules()
    dataset = synthetic.dataset(per_an=7, windows=10, strata=("0",))
    target = synthetic.animals(dataset, "0")[0]
    prior = {"results": {"selected_models": []},
             "path": "synthetic-only", "sha256": "synthetic-only"}
    with tempfile.TemporaryDirectory(prefix="residual_cards_shape_smoke_") as tmp:
        root = Path(tmp)
        cache = baseline.CompositeCache(
            root=root / "cache", legacy_root=root / "legacy", allow_legacy=True)
        memo = PolicyMemo(dataset, cache)
        complete_fit_cache: dict[Any, Any] = {}
        argument_groups: dict[tuple[Any, ...], set[int]] = {}

        def recording_fitter(features, errors, weights, eta, rms):
            signature = (
                float(eta),
                hashlib.sha256(np.ascontiguousarray(errors).tobytes()).hexdigest(),
                hashlib.sha256(np.ascontiguousarray(weights).tobytes()).hexdigest(),
                hashlib.sha256(np.ascontiguousarray(rms).tobytes()).hexdigest(),
            )
            argument_groups.setdefault(signature, set()).add(
                int(np.asarray(features).shape[1]))
            return shape_model.fit_shape(features, errors, weights, eta, rms)

        complete = shape_run.compute_unit(
            dataset, "0", target, prior, memo, complete_fit_cache,
            fitter=recording_fitter,
            baseline_provider=synthetic.mean_outer_baseline)
        complete_rows = complete["rows"]
        complete_scored = all(
            row["m_P"] is not None and row["nll_X0"] is not None
            and row["nll_X1"] is not None for row in complete_rows)
        raw_masses = list(
            complete["stack"]["per_animal_raw_weight_sums"].values())
        balanced_raw_masses = bool(raw_masses) and all(
            abs(value - 1.0 / len(raw_masses)) <= 1e-12 for value in raw_masses)
        shared_source_argument_pairs = sum(
            1 for dimensions in argument_groups.values()
            if dimensions == {8, 10})
        second_target = synthetic.animals(dataset, "0")[1]
        reverse = shape_run.select_eta(
            dataset, "0", second_target, memo, complete_fit_cache,
            fitter=recording_fitter)
        shared_pool = tuple(animal for animal in synthetic.animals(dataset, "0")
                            if animal not in {target, second_target})
        first_direction = {
            (cell["arm"], cell["eta"]): cell["fit_identity"]
            for cell in complete["directed_score_cells"]
            if cell["validation_animal"] == second_target
            and tuple(cell["pool_animals"]) == shared_pool
        }
        reverse_direction = {
            (cell["arm"], cell["eta"]): cell["fit_identity"]
            for cell in reverse["directed_score_cells"]
            if cell["validation_animal"] == target
            and tuple(cell["pool_animals"]) == shared_pool
        }
        role_free_fit_reuse = (
            bool(first_direction)
            and first_direction == reverse_direction
            and all(cell["outer_target_animal"] != cell["validation_animal"]
                    for cell in complete["directed_score_cells"]
                    + reverse["directed_score_cells"]))
        unique_inner_fit_count = sum(
            1 for key in complete_fit_cache
            if isinstance(key, tuple) and key and key[0] == "fit")
        all_directed_cells = (
            complete.get("directed_score_cells", [])
            + reverse.get("directed_score_cells", []))

        x1_fail_cache: dict[Any, Any] = {}

        def fail_x1_fitter(features, errors, weights, eta, rms):
            if np.asarray(features).shape[1] == 10:
                raise shape_model.ShapeError(
                    "synthetic X1-only fit failure", status="synthetic_x1_failure")
            return shape_model.fit_shape(features, errors, weights, eta, rms)

        x1_failure = shape_run.compute_unit(
            dataset, "0", target, prior, memo, x1_fail_cache,
            fitter=fail_x1_fitter,
            baseline_provider=synthetic.mean_outer_baseline)
        x0_rows = [row for row in x1_failure["rows"] if row["nll_X0"] is not None]
        x1_rows = [row for row in x1_failure["rows"] if row["nll_X1"] is not None]

        missing_row_index = synthetic.mark_missing_target(dataset, target, "0")
        missing_label = shape_run.compute_unit(
            dataset, "0", target, prior, memo, complete_fit_cache,
            baseline_provider=synthetic.mean_outer_baseline)
        missing_row = next(row for row in missing_label["rows"]
                           if row["index"] == missing_row_index)
        original_missing_row = next(row for row in complete_rows
                                    if row["index"] == missing_row_index)

        corrupted_dataset = synthetic.dataset(
            per_an=7, windows=10, strata=("0",))
        synthetic.corrupt_window(corrupted_dataset, target, 7, "0")
        corrupted = shape_run.compute_unit(
            corrupted_dataset, "0", target, prior, memo, complete_fit_cache,
            baseline_provider=synthetic.mean_outer_baseline)
        by_target = {row["target"]: row for row in corrupted["rows"]}
        original_by_target = {row["target"]: row for row in complete_rows}
        late_prefix = {
            "future_label_origin_target_7": {
                "m_P": by_target[7]["m_P"],
                "original_m_P": original_by_target[7]["m_P"],
                "status": by_target[7]["status"],
                "nll_X0": by_target[7]["nll_X0"],
                "nll_X1": by_target[7]["nll_X1"],
            },
            "bad_prefix_origins_target_8_9": {
                str(label): {
                    "m_P": by_target[label]["m_P"],
                    "status": by_target[label]["status"],
                } for label in (8, 9)
            },
        }
        lineage = shape_run.selection_artifact(
            dataset, memo, complete_fit_cache, all_directed_cells)
        policy_by_identity = {
            item["policy_identity"]: item for item in lineage["p_policies"]
        }
        outer_source_pool = set(synthetic.animals(dataset, "0")) - {target}
        outer_source_isolated = all(
            animal not in set(policy_by_identity.get(
                details.get("policy_identity"), {}).get("pool_animals", []))
            and set(policy_by_identity.get(
                details.get("policy_identity"), {}).get("pool_animals", []))
            == outer_source_pool - {animal}
            for animal, details in complete["stack"]["animals"].items()
        )
        fit_source_checks = []
        for fit_entry in lineage["shape_fits"]:
            fit_pool = set(fit_entry["pool_animals"])
            source_ids = dict(fit_entry["identity_payload"].get(
                "source_policy_identities") or {})
            fit_source_checks.append(
                len(source_ids) == len(fit_pool)
                and all(
                    animal in fit_pool
                    and source_ids.get(animal) in policy_by_identity
                    and set(policy_by_identity[source_ids[animal]]["pool_animals"])
                    == fit_pool - {animal}
                    for animal in fit_pool
                )
            )
        directed_source_checks = [
            set(cell["pool_animals"]) == set(cell["validation_policy_pool_animals"])
            and cell["outer_target_animal"] not in cell["pool_animals"]
            and cell["validation_animal"] not in cell["pool_animals"]
            and cell["validation_policy_identity"] in policy_by_identity
            and set(policy_by_identity[cell["validation_policy_identity"]][
                "pool_animals"]) == set(cell["pool_animals"])
            for cell in all_directed_cells
        ]
        ppolicy_fold_isolation = all(
            fold["validation_animal"] not in fold["fit_pool_animals"]
            for policy in lineage["p_policies"] for fold in policy["folds"]
        )
        directed_raw_scores_complete = (
            len(all_directed_cells) == 2 * (len(synthetic.animals(dataset, "0")) - 1) * 10
            and all(cell["score_status"] == "scored"
                    and cell["row_scores"]
                    and all(item["nll2"] is not None
                            for item in cell["row_scores"])
                    for cell in all_directed_cells)
        )
        source_files = _listing(root / "cache")
        legacy_files = _listing(root / "legacy")
        cache_stats = dict(cache.stats)

    support_rows = [
        {"index": 0, "record_id": "r0", "nll_X0": 1.0, "nll_X1": 0.5},
        {"index": 1, "record_id": "r1", "nll_X0": 1.0, "nll_X1": 0.5},
    ]
    support_weights = {"r0": 0.5, "r1": 0.5}
    full_support = shape_run.compute_contrast(support_rows, support_weights)
    support_rows[1]["nll_X1"] = None
    missing_support = shape_run.compute_contrast(support_rows, support_weights)

    animal_count = len(synthetic.animals(dataset, "0"))
    checks = {
        "complete_synthetic_unit_scored": complete_scored,
        "source_raw_weight_mass_is_equal_by_animal": balanced_raw_masses,
        "X0_X1_share_errors_weights_and_rms": shared_source_argument_pairs > 0,
        "missing_future_label_preserves_forecast": (
            missing_row["m_P"] is not None
            and missing_row["m_P"] == original_missing_row["m_P"]
            and missing_row["status"] == "target_label_unavailable"
            and missing_row["nll_X0"] is None and missing_row["nll_X1"] is None),
        "bad_future_window_invalidates_only_consuming_prefixes": (
            by_target[7]["m_P"] is not None
            and by_target[7]["m_P"] == original_by_target[7]["m_P"]
            and by_target[7]["status"] == "target_label_unavailable"
            and by_target[8]["m_P"] is None and by_target[9]["m_P"] is None),
        "single_arm_failure_isolated": bool(x0_rows) and not x1_rows,
        "missing_required_contrast_row_is_unavailable_not_renormalized": (
            full_support["value"] == -0.5
            and missing_support["value"] is None
            and missing_support["status"] == "unavailable"
            and missing_support["weight_sum"] == 1.0),
        "nested_source_lineage_present": (
            lineage["p_policy_count"] > 0
            and all(item.get("source_records") for item in lineage["p_policies"])),
        "directed_cells_are_distinct_from_role_free_fits": (
            lineage["directed_validation_score_cell_count"]
            == 2 * (animal_count - 1) * 10
            and unique_inner_fit_count == (2 * animal_count - 3) * 10),
        "swapped_roles_reuse_same_fit_identity": role_free_fit_reuse,
        "outer_source_Ppolicy_excludes_training_animal": outer_source_isolated,
        "inner_shape_source_Ppolicy_excludes_training_animal": (
            bool(fit_source_checks) and all(fit_source_checks)),
        "directed_contexts_exclude_outer_and_validation_animals": (
            bool(directed_source_checks) and all(directed_source_checks)),
        "every_Ppolicy_fold_excludes_its_validation_animal": ppolicy_fold_isolation,
        "directed_raw_NLL_cells_are_complete": directed_raw_scores_complete,
    }
    return {
        "schema": "toyoshima_residual_cards_shape_synthetic_smoke_v1",
        "synthetic": {
            "animals": len(synthetic.animals(dataset, "0")),
            "windows": 10,
            "rows_per_record": 4,
            "target_animal": target,
            "input_identity": "synthetic",
        },
        "checks": checks,
        "complete_unit": {
            "status": complete["status"],
            "row_count": len(complete_rows),
            "scored_rows": sum(
                1 for row in complete_rows
                if row["nll_X0"] is not None and row["nll_X1"] is not None),
            "source_stack_identity": complete["stack"]["identity"],
            "source_policy_by_animal": complete["stack"]["animals"],
            "raw_weight_sum": complete["stack"]["unnormalized_weight_sum"],
            "per_animal_raw_weight_sums":
                complete["stack"]["per_animal_raw_weight_sums"],
            "shared_source_argument_pairs": shared_source_argument_pairs,
            "directed_score_cells": len(complete["directed_score_cells"]),
        },
        "source_isolation_evidence": {
            "outer_target_source_pool": sorted(outer_source_pool),
            "outer_source_Ppolicy_checks": len(complete["stack"]["animals"]),
            "shape_fit_source_Ppolicy_checks": len(fit_source_checks),
            "shape_fit_source_Ppolicy_all_pass": (
                bool(fit_source_checks) and all(fit_source_checks)),
            "directed_validation_context_checks": len(directed_source_checks),
            "directed_contexts_all_pass": (
                bool(directed_source_checks) and all(directed_source_checks)),
            "Ppolicy_fold_checks": sum(
                len(item["folds"]) for item in lineage["p_policies"]),
            "Ppolicy_folds_all_pass": ppolicy_fold_isolation,
            "directed_raw_score_cells": len(all_directed_cells),
            "directed_raw_score_cells_all_complete": directed_raw_scores_complete,
        },
        "missing_label_row": missing_row,
        "late_prefix": late_prefix,
        "single_arm_failure": {
            "status": x1_failure["status"],
            "x0_scored_rows": len(x0_rows),
            "x1_scored_rows": len(x1_rows),
            "x1_eta": x1_failure["eta"]["X1"],
        },
        "full_support_probe": {
            "complete": full_support,
            "one_required_cell_missing": missing_support,
        },
        "selection_lineage": lineage,
        "cache_boundary": {
            "temporary_cache_root_outside_repo": True,
            "new_cache_files": len(source_files),
            "legacy_files": legacy_files,
            "cache_stats": cache_stats,
        },
        "note": "Synthetic-only execution through the real nested Ppolicy/source/shape producer path; no real cohort input, fit or target score.",
    }


def cmd_shape_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Run synthetic H_shape source, forecast, arm and support proofs only."""
    started = time.perf_counter()
    summary = _shape_smoke_checks()
    summary.update({
        "created_utc": _utc_now(),
        "argv": list(sys.argv),
        "environment": _environment(),
        "code_sha256": _shape_code_hashes(),
        "runtime_seconds": time.perf_counter() - started,
    })
    passed = all(bool(value) for value in summary["checks"].values())
    summary["passed"] = passed
    path = Path(args.receipt) if args.receipt else RECEIPTS / "shape_smoke_inner.json"
    sha = _write(path, summary, overwrite=args.overwrite)
    return {
        "stage": "shape-smoke",
        "receipt": str(path),
        "receipt_sha256": sha,
        "passed": passed,
        "checks": summary["checks"],
        "rows": summary["complete_unit"]["row_count"],
        "runtime_seconds": summary["runtime_seconds"],
        "exit_code": 0 if passed else 1,
    }


def cmd_shape_smoke_capture(args: argparse.Namespace) -> dict[str, Any]:
    """Capture an actual synthetic shape-smoke Python subprocess."""
    inner = (Path(args.inner_receipt) if args.inner_receipt
             else RECEIPTS / "shape_smoke_inner.json")
    capture = (Path(args.receipt) if args.receipt
               else RECEIPTS / "shape_smoke_capture.json")
    argv = [
        sys.executable, "-B", "-m",
        "experiments.toyoshima_residual_cards.runner", "shape-smoke",
        "--receipt", str(inner), "--overwrite",
    ]
    overrides = {key: "1" for key in THREAD_KEYS}
    overrides["PYTHONDONTWRITEBYTECODE"] = "1"
    environment = dict(os.environ)
    environment.update(overrides)
    started = time.perf_counter()
    completed = subprocess.run(
        argv, cwd=str(baseline.ROOT), env=environment,
        capture_output=True, text=True, check=False)
    payload = {
        "schema": "toyoshima_residual_cards_shape_smoke_capture_v1",
        "created_utc": _utc_now(),
        "argv": argv,
        "sys_executable": sys.executable,
        "cwd": str(baseline.ROOT),
        "environment": {
            "overrides": overrides,
            "inherited_from_parent": True,
        },
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "exit_code": int(completed.returncode),
        "wall_seconds": time.perf_counter() - started,
        "inner_receipt": {
            "path": str(inner),
            "sha256": (baseline.old_data.sha256_file(inner)
                       if inner.is_file() else None),
            "bytes": inner.stat().st_size if inner.is_file() else None,
        },
        "code_sha256": _shape_code_hashes(),
        "real_cohort_fit_or_score": False,
    }
    sha = _write(capture, payload, overwrite=args.overwrite)
    return {
        "stage": "shape-smoke-capture",
        "receipt": str(capture),
        "receipt_sha256": sha,
        "inner_receipt_sha256": payload["inner_receipt"]["sha256"],
        "exit_code": 0 if completed.returncode == 0 else 1,
        "python_exit_code": int(completed.returncode),
        "wall_seconds": payload["wall_seconds"],
    }


def cmd_shape(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the real H_shape card only after Main's explicit release."""
    if not args.execute:
        raise SystemExit(
            "refusing real H_shape execution without --execute "
            "(Main's post-Gate-3 release is required)")
    started = time.perf_counter()
    shape_run = _shape_modules()
    dataset = baseline.load_dataset()
    cache = baseline.CompositeCache()
    outcome = shape_run.run(dataset, cache)
    created = _utc_now()
    results = dict(outcome)
    selection = dict(results.pop("selection_artifact"))
    results.update({
        "argv": list(sys.argv),
        "environment": _environment(),
        "created_utc": created,
        "code_sha256": _shape_code_hashes(),
        "real_cohort_fit_or_score": True,
    })
    results_path = Path(args.receipt) if args.receipt else shape_run.RESULTS_PATH
    results_sha = _write(results_path, results, overwrite=args.overwrite)
    selection.update({
        "created_utc": created,
        "argv": list(sys.argv),
        "environment": _environment(),
        "code_sha256": _shape_code_hashes(),
    })
    selection_path = (Path(args.selection) if args.selection
                      else shape_run.SELECTION_PATH)
    selection_sha = _write(selection_path, selection, overwrite=args.overwrite)
    execution = {
        "schema": "toyoshima_residual_cards_shape_execution_v1",
        "created_utc": created,
        "argv": list(sys.argv),
        "environment": _environment(),
        "exit_status": "completed" if outcome["status"] == "completed" else "incomplete",
        "wall_seconds": time.perf_counter() - started,
        "results": {"path": str(results_path), "sha256": results_sha},
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "contrast": outcome["contrast"],
        "counts": selection["counts"],
    }
    execution_path = RECEIPTS / "shape_execution.json"
    execution_sha = _write(execution_path, execution, overwrite=args.overwrite)
    return {
        "stage": "shape",
        "results": str(results_path), "results_sha256": results_sha,
        "selection": str(selection_path), "selection_sha256": selection_sha,
        "execution_receipt": str(execution_path),
        "execution_receipt_sha256": execution_sha,
        "status": outcome["status"],
        "contrast": outcome["contrast"],
        "counts": selection["counts"],
        "runtime_seconds": time.perf_counter() - started,
    }


COMMANDS = {
    "check": cmd_check,
    "jobs": cmd_jobs,
    "smoke": cmd_smoke,
    "smoke-capture": cmd_smoke_capture,
    "mean-plan": cmd_mean_plan,
    "mean": cmd_mean,
    "mean-smoke": cmd_mean_smoke,
    "verification": cmd_verification,
    "shape-plan": cmd_shape_plan,
    "shape-smoke": cmd_shape_smoke,
    "shape-smoke-capture": cmd_shape_smoke_capture,
    "shape": cmd_shape,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toyoshima_residual_cards",
        description="Shared baseline P-policy and residual-card experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    help_texts = {
        "check": "verify frozen design and every input file",
        "jobs": "enumerate out-of-fold baseline coverage (no fit)",
        "smoke": "synthetic shared-layer end-to-end check (no real fit)",
        "smoke-capture": "capture the shared-layer synthetic smoke subprocess",
        "mean-plan": "enumerate the H_mean job plan (no fit)",
        "mean": "execute H_mean after its explicit release",
        "mean-smoke": "synthetic H_mean end-to-end check (no real fit)",
        "verification": "capture pytest, the synthetic smoke and the read-only audit",
        "shape-plan": "enumerate exact H_shape sources and job identities (no fit)",
        "shape-smoke": "synthetic H_shape nested source/forecast/score proof",
        "shape-smoke-capture": "capture the H_shape synthetic smoke subprocess",
        "shape": "execute H_shape after Main's explicit post-Gate-3 release",
    }
    for name, help_text in help_texts.items():
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("--receipt", type=str, default=None)
        sub.add_argument("--inner-receipt", type=str, default=None)
        sub.add_argument("--selection", type=str, default=None)
        sub.add_argument("--overwrite", action="store_true")
        if name in {"mean", "shape"}:
            sub.add_argument("--execute", action="store_true")
        sub.set_defaults(func=COMMANDS[name])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return int(result.get("exit_code", 0) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
