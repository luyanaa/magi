#!/usr/bin/env python3
"""Train and evaluate the real-data latent temporal-refinement M sweep."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

M_GRID = (1, 3, 6, 15)
EXPECTED_PATH_WEIGHTS = {
    "forecast_crps": 0.25,
    "forecast_path_energy": 1.0,
    "forecast_path_autocorr": 0.05,
    "forecast_overdispersion": 0.1,
}
HYPOTHESIS = (
    "If coarse temporal state is limiting, increasing M should improve path "
    "energy score, autocorrelation error, and TDE-RICA kernel-transition "
    "distance without requiring an increase in trace(Q). Encoded residuals "
    "should decrease or become less temporally predictable. M=3 or M=6 may "
    "outperform M=15; no monotonicity is assumed."
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _directory_sha256(path: Path) -> str:
    """Hash a checkpoint directory by sorted relative names and file bytes."""
    root = Path(path)
    entries = list(root.rglob("*"))
    if any(item.is_symlink() for item in entries):
        raise RuntimeError(f"checkpoint directory contains a symlink: {root}")
    files = sorted(item for item in entries if item.is_file())
    if not files:
        raise RuntimeError(f"checkpoint directory is empty: {root}")
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256_file(item)))
    return digest.hexdigest()


def _record_optimizer_update(counters: Dict[str, Any], name: str) -> None:
    counters["optimizer_steps"] += 1
    counters["optimizer_classes"][name] = (
        counters["optimizer_classes"].get(name, 0) + 1)


def _install_deepspeed_optimizer_counter(engine, counters) -> None:
    """Count successful calls to the underlying optimizer, not engine microsteps."""
    optimizer = getattr(engine, "optimizer", None)
    if optimizer is None:
        raise RuntimeError("DeepSpeed engine has no optimizer")
    seen = set()
    while id(optimizer) not in seen:
        seen.add(id(optimizer))
        nested = getattr(optimizer, "optimizer", None)
        if (nested is None or nested is optimizer
                or not callable(getattr(nested, "step", None))):
            break
        optimizer = nested
    if not callable(getattr(optimizer, "step", None)):
        raise RuntimeError("DeepSpeed optimizer has no step method")
    if getattr(optimizer, "_m6_update_counter_installed", False):
        return

    original_step = optimizer.step

    def counted_step(*positional, **keyword):
        result = original_step(*positional, **keyword)
        _record_optimizer_update(counters, type(optimizer).__name__)
        return result

    optimizer.step = counted_step
    optimizer._m6_update_counter_installed = True


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    _write_json(temporary, value)
    temporary.replace(path)

def _load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return value


def _canonical_hash(value: Any) -> str:
    return _sha256_bytes(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8"))


def _resolve_profile_paths(profile: Dict[str, Any], source_path: Path) -> None:
    root = Path(profile["root"])
    if not root.is_absolute():
        root = (source_path.parent / root).resolve()
    profile["root"] = str(root)
    channel_order = profile.get("channel_order_file")
    if channel_order:
        channel_path = Path(channel_order)
        if not channel_path.is_absolute():
            channel_path = (source_path.parent / channel_path).resolve()
        profile["channel_order_file"] = str(channel_path)


def _validate_contract(config_path: Path, profile: Dict[str, Any]) -> None:
    config = _load_json(config_path)
    features = config.get("features", {})
    if features.get("transition_mode") != "sde":
        raise ValueError("the M sweep requires the configured SDE model")
    if int(features.get("stochastic_samples", 0)) != 8:
        raise ValueError("S_train must remain 8 for the requested sweep")
    if type(profile.get("batch_size")) is not int or profile["batch_size"] != 1:
        raise ValueError("the fixed M-sweep protocol requires batch_size=1")
    if float(profile.get("seq_seconds", 0.0)) != 15.0:
        raise ValueError("the sweep requires fixed 15-second windows")
    if int(profile.get("future_steps", 0)) != 8:
        raise ValueError("the sweep requires the existing eight-step target horizon")
    if int(profile.get("rollout_steps", 0)) != 8:
        raise ValueError("the sweep requires the existing eight-step rollout horizon")
    if profile.get("return_next_step_targets") is not True:
        raise ValueError("the fixed endpoint-to-window target operator must remain enabled")
    for key, expected in EXPECTED_PATH_WEIGHTS.items():
        if float(profile.get(key, float("nan"))) != expected:
            raise ValueError(
                f"path-loss weight {key} changed: expected {expected}, "
                f"got {profile.get(key)!r}")
    if not profile.get("root"):
        raise ValueError("the data profile must define a data root")


def _make_m_profile(
    base_profile_path: Path,
    config_path: Path,
    m_value: int,
    seed: int,
    destination: Path,
) -> Dict[str, Any]:
    profile = _load_json(base_profile_path)
    _resolve_profile_paths(profile, base_profile_path)
    profile["latent_substeps_per_window"] = m_value
    profile["seed"] = int(profile.get("seed", 0))
    profile["loader_seed"] = seed
    profile["control_note"] = (
        "Frozen endpoint-to-window observation operator and aligned-control "
        "resampling. Each nominal 15-second window uses "
        f"latent_substeps_per_window={m_value} Euler-Maruyama steps "
        f"(dt=15/{m_value} seconds); per-recording dt remains authoritative. "
        "This path-law sweep is not controlled-response evidence."
    )
    _validate_contract(config_path, profile)
    if not Path(profile["root"]).is_dir():
        raise FileNotFoundError(f"data root does not exist: {profile['root']}")
    channel_order = profile.get("channel_order_file")
    if channel_order and not Path(channel_order).is_file():
        raise FileNotFoundError(f"channel order file does not exist: {channel_order}")
    _write_json(destination, profile)
    return profile


def _phase_budgets(phase_steps: int) -> List[Tuple[str, int]]:
    import train

    phases = train.cap_phase_steps(train.parse_phases("1"), phase_steps)
    if len(phases) != 6:
        raise RuntimeError(f"phase 1 expanded to {len(phases)} phases, expected P1-P6")
    budgets = []
    for index, phase in enumerate(phases, start=1):
        optimizer = str(phase.get("optimizer", "adamw")).lower()
        if optimizer != "adamw":
            raise RuntimeError(
                f"phase P{index} uses {optimizer!r}; update counting expects AdamW")
        if int(phase.get("gradient_accumulation", 1)) != 1:
            raise RuntimeError("fixed update accounting requires accumulation=1")
        budgets.append((str(phase.get("name", f"P{index}")),
                        int(phase["total_steps"])))
    return budgets


def _run_command(command: Sequence[str], log_path: Path, *, env=None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[command] " + " ".join(command), flush=True)
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            list(command), cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def _train_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from brain_moe_pinn import BrainMoEPINN
    from brain_moe_pinn.training.training_loop import BrainMoETrainer

    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    previous_counters = (
        _load_json(args.counter_output)
        if resume_checkpoint is not None and args.counter_output.is_file()
        else {})
    if (resume_checkpoint is not None
            and int(previous_counters.get("seed", -1)) != seed):
        raise RuntimeError("resume counters use a different training seed")
    resume_history = list(previous_counters.get("resume_history", []))
    if resume_checkpoint is not None:
        resume_history.append(previous_counters.get("resume_checkpoint", {}))
    counters: Dict[str, Any] = {
        "seed": seed,
        "optimizer_steps": int(previous_counters.get("optimizer_steps", 0)),
        "optimizer_classes": dict(
            previous_counters.get("optimizer_classes", {})),
        "latent_transition_calls": int(
            previous_counters.get("latent_transition_calls", 0)),
        "latent_transition_evaluations": int(
            previous_counters.get("latent_transition_evaluations", 0)),
        "cuda_peak_memory_allocated_bytes": int(
            previous_counters.get(
                "cuda_peak_memory_allocated_bytes", 0) or 0),
        "cuda_peak_memory_reserved_bytes": int(
            previous_counters.get(
                "cuda_peak_memory_reserved_bytes", 0) or 0),
        "deepspeed_enabled": bool(
            previous_counters.get("deepspeed_enabled", False)),
        "resume_checkpoint": previous_counters.get("resume_checkpoint"),
        "resume_history": resume_history,
        "completed": False,
    }

    original_advance = BrainMoEPINN._advance_latent

    def counted_advance(self, z, *positional, **keyword):
        if self.training and torch.is_grad_enabled():
            counters["latent_transition_calls"] += 1
            counters["latent_transition_evaluations"] += int(z.shape[0])
        return original_advance(self, z, *positional, **keyword)

    BrainMoEPINN._advance_latent = counted_advance
    original_adamw_step = torch.optim.AdamW.step
    count_native_optimizer_steps = True

    def counted_adamw_step(optimizer, *positional, **keyword):
        result = original_adamw_step(optimizer, *positional, **keyword)
        if count_native_optimizer_steps:
            _record_optimizer_update(counters, type(optimizer).__name__)
        return result

    torch.optim.AdamW.step = counted_adamw_step

    original_train = BrainMoETrainer.train

    def counted_train(trainer, *positional, **keyword):
        nonlocal count_native_optimizer_steps
        engine = getattr(trainer, "ds_engine", None)
        if engine is not None:
            count_native_optimizer_steps = False
            _install_deepspeed_optimizer_counter(engine, counters)
        return original_train(trainer, *positional, **keyword)

    BrainMoETrainer.train = counted_train

    def record_cuda_peak():
        if torch.cuda.is_available():
            counters["cuda_peak_memory_allocated_bytes"] = max(
                counters["cuda_peak_memory_allocated_bytes"],
                int(torch.cuda.max_memory_allocated()))
            counters["cuda_peak_memory_reserved_bytes"] = max(
                counters["cuda_peak_memory_reserved_bytes"],
                int(torch.cuda.max_memory_reserved()))

    original_save_checkpoint = BrainMoETrainer.save_checkpoint

    def save_checkpoint_with_counters(
            trainer, step, phase, filename=None):
        is_m6_phase_boundary = (
            int(step) == args.phase_steps
            and any(f" P{phase_number}:" in str(phase)
                    for phase_number in range(1, 7)))
        checkpoint_name = f"checkpoint_{phase}_step{step}.pt"
        if (filename is None and trainer.is_main_process
                and is_m6_phase_boundary
                and getattr(trainer, "ds_engine", None) is not None):
            ds_checkpoint_name = checkpoint_name[:-3] + "_ds"
            ds_checkpoint_path = (
                Path(trainer.checkpoint_dir) / ds_checkpoint_name)
            if ds_checkpoint_path.exists():
                shutil.rmtree(ds_checkpoint_path)
        result = original_save_checkpoint(
            trainer, step, phase, filename=filename)
        if (filename is None and trainer.is_main_process
                and is_m6_phase_boundary):
            checkpoint_path = Path(trainer.checkpoint_dir) / checkpoint_name
            if checkpoint_path.is_file():
                deepspeed_enabled = getattr(trainer, "ds_engine", None) is not None
                checkpoint_entry = {
                    "file": checkpoint_name,
                    "phase": str(phase),
                    "step": int(step),
                }
                counters["deepspeed_enabled"] = deepspeed_enabled
                if deepspeed_enabled:
                    ds_checkpoint_name = (
                        checkpoint_name[:-3] + "_ds"
                        if checkpoint_name.endswith(".pt")
                        else checkpoint_name + "_ds")
                    ds_checkpoint_path = (
                        Path(trainer.checkpoint_dir) / ds_checkpoint_name)
                    if (not ds_checkpoint_path.is_dir()
                            or not any(ds_checkpoint_path.rglob("*"))):
                        raise RuntimeError(
                            "DeepSpeed phase checkpoint lacks native optimizer state")
                    checkpoint_entry["deepspeed_checkpoint"] = (
                        ds_checkpoint_name)
                    checkpoint_entry["deepspeed_checkpoint_sha256"] = (
                        _directory_sha256(ds_checkpoint_path))
                record_cuda_peak()
                counters["resume_checkpoint"] = checkpoint_entry
                _write_json_atomic(args.counter_output, counters)
        return result

    BrainMoETrainer.save_checkpoint = save_checkpoint_with_counters
    args.counter_output.parent.mkdir(parents=True, exist_ok=True)
    train_argv = [
        str(ROOT / "train.py"),
        "--phase", "1",
        "--phase_steps", str(args.phase_steps),
        "--seed", str(seed),
        "--config", str(args.config.resolve()),
        "--data", str(args.data_profile.resolve()),
        "--log_dir", str(args.log_dir.resolve()),
        "--checkpoint_dir", str(args.checkpoint_dir.resolve()),
        "--deepspeed_config", str((ROOT / "configs/ds_config_zero2.json").resolve()),
    ]
    if resume_checkpoint is not None:
        train_argv.extend(["--resume", str(resume_checkpoint.resolve())])
    try:
        sys.argv = train_argv
        import train
        train.main()
        counters["completed"] = True
    except BaseException as error:
        counters["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record_cuda_peak()
        if counters["completed"]:
            _write_json_atomic(args.counter_output, counters)


def _aggregate_mean(aggregate: Dict[str, Any], name: str) -> Optional[float]:
    value = aggregate.get(name)
    if not isinstance(value, dict):
        return None
    mean = value.get("mean")
    return None if mean is None else float(mean)


def _group_metrics(evaluation: Dict[str, Any]) -> Dict[str, Any]:
    aggregate = evaluation.get("aggregate", {})
    by_horizon = evaluation.get("aggregate_by_horizon", {})

    def horizon_values(metric: str) -> Dict[str, Optional[float]]:
        return {
            str(horizon): _aggregate_mean(entry.get("metrics", {}), metric)
            for horizon, entry in sorted(
                by_horizon.items(), key=lambda item: int(item[0]))
        }

    return {
        "point_marginal": {
            "marginal_crps": _aggregate_mean(aggregate, "marginal_crps"),
            "r_sigma_by_horizon": horizon_values("r_sigma"),
            "overdispersion_penalty": _aggregate_mean(
                aggregate, "path_overdispersion_penalty"),
        },
        "path": {
            "energy_score": _aggregate_mean(aggregate, "path_energy_score"),
            "autocorrelation_mse": _aggregate_mean(
                aggregate, "path_autocorrelation_mse"),
            "native_autocorrelation_mse": _aggregate_mean(
                aggregate, "native_autocorr_mse"),
        },
        "state_dynamics": {
            "D_kernel_tderica": _aggregate_mean(
                aggregate, "sample_kernel_transition_mean"),
            "D_kernel_by_horizon": horizon_values(
                "sample_kernel_transition_mean"),
        },
        "distribution": {
            "pooled_sample_wasserstein1": _aggregate_mean(
                aggregate, "pooled_sample_w1"),
            "pooled_sample_kl": _aggregate_mean(
                aggregate, "pooled_sample_kl"),
        },
        "latent_stochasticity": {
            "P_f_drift_power": _aggregate_mean(
                aggregate, "sde_drift_power_pf"),
            "P_D_trace_q": _aggregate_mean(aggregate, "sde_trace_q"),
        },
        "encoded_residual": {
            "raw_rms": _aggregate_mean(
                aggregate, "encoded_transition_residual_raw_rms"),
            "trusted_standardized_rms": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_trusted_standardized_rms"),
            "valid_dimension_fraction": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_valid_dimension_fraction"),
            "predictive_std_median": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_predictive_std_median"),
            "predictive_std_p05": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_predictive_std_p05"),
            "predictive_std_p95": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_predictive_std_p95"),
            "lag_autocorrelation_rms_1": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_lag_autocorr_rms_1"),
            "lag_autocorrelation_rms_2": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_lag_autocorr_rms_2"),
            "lag_autocorrelation_rms_4": _aggregate_mean(
                aggregate,
                "encoded_transition_residual_lag_autocorr_rms_4"),
        },
    }


def _format_value(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (int, float)):
        return f"{value:.6g}"
    return str(value)


def _summary_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Temporal-refinement M sweep",
        "",
        f"Run status: {summary.get('run_status', 'unknown')}.",
        "Completed M values: " + (
            ", ".join(str(run["M"]) for run in summary["runs"]) or "none") + ".",
        "",
        f"Hypothesis: {summary['protocol']['hypothesis']}",
        "",
        "No aggregate rank or scalar score is computed. Metrics remain grouped by interpretation.",
        "",
        "## Compute",
        "",
        "| M | dt (s) | Optimizer updates | Latent transition evaluations | S_train | S_diagnostic |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for run in summary["runs"]:
        lines.append(
            f"| {run['M']} | {_format_value(run['dt_s'])} | "
            f"{run['optimizer_steps']} | {run['latent_transition_evaluations']} | "
            f"{run['S_train']} | {run['S_diagnostic']} |")
    lines.append("")
    groups = [
        ("Point / marginal", "point_marginal", [
            ("Marginal CRPS", "marginal_crps"),
            ("Overdispersion penalty", "overdispersion_penalty"),
        ]),
        ("Path", "path", [
            ("Path energy score", "energy_score"),
            ("Path autocorrelation MSE", "autocorrelation_mse"),
            ("Native autocorrelation MSE", "native_autocorrelation_mse"),
        ]),
        ("State dynamics", "state_dynamics", [
            ("TDE-RICA D_kernel", "D_kernel_tderica"),
        ]),
        ("Distribution", "distribution", [
            ("Pooled-sample W1", "pooled_sample_wasserstein1"),
            ("Pooled-sample KL", "pooled_sample_kl"),
        ]),
        ("Latent stochasticity", "latent_stochasticity", [
            ("P_f = E||f(z)||^2", "P_f_drift_power"),
            ("P_D = E[trace Q(z)]", "P_D_trace_q"),
        ]),
        ("Encoded residual", "encoded_residual", [
            ("Raw RMS", "raw_rms"),
            ("Trusted standardized RMS", "trusted_standardized_rms"),
            ("Trusted dimension fraction", "valid_dimension_fraction"),
            ("Mean per-window predictive std median", "predictive_std_median"),
            ("Mean per-window predictive std p05", "predictive_std_p05"),
            ("Mean per-window predictive std p95", "predictive_std_p95"),
            ("Lag-1 autocorrelation RMS", "lag_autocorrelation_rms_1"),
            ("Lag-2 autocorrelation RMS", "lag_autocorrelation_rms_2"),
            ("Lag-4 autocorrelation RMS", "lag_autocorrelation_rms_4"),
        ]),
    ]
    for title, group_name, metrics in groups:
        lines.extend([
            f"## {title}",
            "",
            "| M | dt (s) | " + " | ".join(label for label, _ in metrics) + " |",
            "|---:|---:|" + "---:|" * len(metrics),
        ])
        for run in summary["runs"]:
            group = run["groups"][group_name]
            row = [str(run["M"]), _format_value(run["dt_s"])]
            row.extend(_format_value(group.get(key)) for _, key in metrics)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.extend([
        "## Calibration r_sigma(H)",
        "",
        "| M | dt (s) | Horizon | r_sigma |",
        "|---:|---:|---:|---:|",
    ])
    for run in summary["runs"]:
        for horizon, value in run["groups"]["point_marginal"]["r_sigma_by_horizon"].items():
            lines.append(
                f"| {run['M']} | {_format_value(run['dt_s'])} | "
                f"{horizon} | {_format_value(value)} |")
    lines.append("")
    return "\n".join(lines)


def _validation_contract(evaluation: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sample_ids": [str(report["sample_id"]) for report in evaluation["samples"]],
        "window_sha256": [
            report["validation_window_sha256"] for report in evaluation["samples"]],
        "skipped_sample_ids": [
            str(item.get("sample_id")) for item in evaluation.get("skipped", [])],
    }


def _validate_evaluation(
    evaluation: Dict[str, Any],
    *,
    diagnostic_samples: int,
    expected_config_sha256: str,
) -> None:
    if evaluation.get("split") != "val":
        raise RuntimeError("evaluation did not use the held-out validation split")
    if evaluation.get("sde_samples") != diagnostic_samples:
        raise RuntimeError("diagnostic realization count does not match the protocol")
    if evaluation.get("device") != "cuda":
        raise RuntimeError(f"evaluation did not run on CUDA: {evaluation.get('device')}")
    info = evaluation.get("checkpoint_info", {})
    if info.get("config_match") is not True:
        raise RuntimeError("evaluation checkpoint/config fingerprint mismatch")
    if info.get("evaluated_config_sha256") != expected_config_sha256:
        raise RuntimeError("evaluation config hash differs from the frozen model config")
    if info.get("missing_keys") or info.get("unexpected_keys"):
        raise RuntimeError("checkpoint load was not structurally exact")
    if "P6" not in str(info.get("checkpoint_phase", "")):
        raise RuntimeError("evaluation checkpoint is not the final P6 checkpoint")
    if not evaluation.get("samples"):
        raise RuntimeError("validation evaluation produced no scored windows")
    for report in evaluation["samples"]:
        if int(report.get("n_realizations", 0)) != diagnostic_samples:
            raise RuntimeError(
                f"sample {report.get('sample_id')} has "
                f"{report.get('n_realizations')} diagnostic paths")
        residual = report.get("encoded_transition_residual_diagnostics", {})
        if int(residual.get("predictive_sample_count", 0)) != diagnostic_samples:
            raise RuntimeError("encoded residual did not use S_diagnostic")


def _protocol(
    *,
    config_path: Path,
    base_profile_path: Path,
    base_profile: Dict[str, Any],
    phase_steps: int,
    seed: int,
    diagnostic_samples: int,
    max_samples: int,
    sigma_min: float,
    budgets: List[Tuple[str, int]],
) -> Dict[str, Any]:
    return {
        "name": "temporal_refinement_m_sweep",
        "hypothesis": HYPOTHESIS,
        "m_values": list(M_GRID),
        "window_seconds": 15.0,
        "dt_seconds_by_m": {str(m): 15.0 / m for m in M_GRID},
        "S_train": 8,
        "batch_size": int(base_profile["batch_size"]),
        "S_diagnostic": diagnostic_samples,
        "diagnostic_mode": "offline/no_grad; independent of training sample count",
        "seed": seed,
        "split_seed": int(base_profile.get("seed", 0)),
        "loader_seed": seed,
        "randomness_policy": (
            "same Python/NumPy/Torch seed family and DataLoader seed per M; "
            "no common-random-number coupling is claimed"),
        "validation_split": "val",
        "max_validation_samples": max_samples,
        "rollout_horizons": 8,
        "encoded_residual_sigma_min": sigma_min,
        "phase_selector": "1 (scratch initialization; P1-P6)",
        "phase_steps_cap": phase_steps,
        "phase_budgets": [
            {"phase": name, "updates": count} for name, count in budgets],
        "planned_optimizer_updates_per_m": sum(count for _, count in budgets),
        "path_loss_weights": dict(EXPECTED_PATH_WEIGHTS),
        "path_loss_lags_seconds": base_profile.get(
            "forecast_path_lags_seconds"),
        "overdispersion_relative_floor": base_profile.get(
            "forecast_overdispersion_relative_floor"),
        "observation_operator": (
            "unchanged production endpoint-to-window target operator; aligned "
            "controls retain profile resampling and per-recording dt"),
        "base_profile_sha256": _sha256_file(base_profile_path),
        "model_config_sha256": _sha256_file(config_path),
        "checkpoint_initialization": (
            "fresh random initialization for each M; no resume or init checkpoint"),
    }


def _write_summary(output_dir: Path, summary: Dict[str, Any]) -> None:
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(_summary_markdown(summary))


def _run(args: argparse.Namespace) -> None:
    if not args.m_values or len(set(args.m_values)) != len(args.m_values):
        raise ValueError("--m-values must be non-empty and unique")
    if any(value not in M_GRID for value in args.m_values):
        raise ValueError(f"--m-values must be selected from {M_GRID}")
    if args.phase_steps < 1 or args.max_samples < 1:
        raise ValueError("phase steps and max samples must be positive")
    if args.rollout != 8:
        raise ValueError("the frozen validation contract requires rollout=8")
    if args.diagnostic_samples not in (32, 64):
        raise ValueError("S_diagnostic must be 32 or 64")
    if args.sigma_min < 0:
        raise ValueError("--sigma-min must be non-negative")

    config_path = args.config.resolve()
    base_profile_path = args.base_profile.resolve()
    if not config_path.is_file() or not base_profile_path.is_file():
        raise FileNotFoundError("model config or base data profile is missing")
    base_profile = _load_json(base_profile_path)
    _resolve_profile_paths(base_profile, base_profile_path)
    _validate_contract(config_path, base_profile)
    budgets = _phase_budgets(args.phase_steps)
    base_protocol = _protocol(
        config_path=config_path,
        base_profile_path=base_profile_path,
        base_profile=base_profile,
        phase_steps=args.phase_steps,
        seed=args.seed,
        diagnostic_samples=args.diagnostic_samples,
        max_samples=args.max_samples,
        sigma_min=args.sigma_min,
        budgets=budgets,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    full_budget = args.phase_steps == 3000 and args.max_samples == 10000
    run_kind = (
        "full_sweep" if tuple(args.m_values) == M_GRID and full_budget
        else "full_budget_subset" if full_budget
        else "preflight_or_partial")
    protocol = {
        **base_protocol,
        "selected_m_values": list(args.m_values),
        "run_kind": run_kind,
        "run_status": "in_progress",
        "metric_aggregation": (
            "evaluation aggregates are means across scored validation windows; "
            "predictive-std p05/p50/p95 are means of per-window quantiles"),
        "validation_window_hash_contract": (
            "SHA-256 covers inputs, targets, masks, and raw aligned controls "
            "before M-specific resampling; per-M sample IDs and hashes must match"),
    }
    _write_json(output_dir / "protocol.json", protocol)
    expected_updates = base_protocol["planned_optimizer_updates_per_m"]
    validation_reference = None
    summary: Dict[str, Any] = {
        "protocol": protocol,
        "run_status": "in_progress",
        "validation_contract": None,
        "runs": [],
    }

    for m_value in args.m_values:
        run_dir = output_dir / f"M_{m_value}"
        run_dir.mkdir(parents=True, exist_ok=True)
        profile_path = run_dir / "data_profile.json"
        _make_m_profile(
            base_profile_path, config_path, m_value, args.seed, profile_path)
        run_fingerprint = _canonical_hash({
            **base_protocol,
            "M": m_value,
            "dt_s": 15.0 / m_value,
            "profile_sha256": _sha256_file(profile_path),
        })
        metadata_path = run_dir / "run_metadata.json"
        counters_path = run_dir / "training_counters.json"
        evaluation_path = run_dir / "evaluation.json"
        checkpoint_dir = run_dir / "checkpoints"
        log_dir = run_dir / "logs"
        metadata = _load_json(metadata_path) if metadata_path.exists() else {}
        if metadata and metadata.get("protocol_fingerprint") != run_fingerprint:
            raise RuntimeError(
                f"existing M={m_value} artifacts use another protocol; "
                "use a new --output-dir")

        counter_data = (
            _load_json(counters_path) if counters_path.exists() else None)
        training_complete = (
            bool(metadata)
            and metadata.get("protocol_fingerprint") == run_fingerprint
            and bool(counter_data)
            and counter_data.get("completed") is True
            and int(counter_data.get("optimizer_steps", -1)) == expected_updates
        )
        if not training_complete:
            evaluation_path.unlink(missing_ok=True)
            counters_path.unlink(missing_ok=True)
            _write_json(metadata_path, {
                "M": m_value,
                "dt_s": 15.0 / m_value,
                "status": "training",
                "protocol_fingerprint": run_fingerprint,
                "started_unix_time": time.time(),
                "data_profile": str(profile_path),
                "log_dir": str(log_dir),
                "checkpoint_dir": str(checkpoint_dir),
            })
            child_env = os.environ.copy()
            child_env["PYTHONHASHSEED"] = str(args.seed)
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker",
                "--config", str(config_path),
                "--data-profile", str(profile_path),
                "--phase-steps", str(args.phase_steps),
                "--seed", str(args.seed),
                "--counter-output", str(counters_path),
                "--log-dir", str(log_dir),
                "--checkpoint-dir", str(checkpoint_dir),
            ]
            _run_command(command, run_dir / "training.log", env=child_env)
            counter_data = _load_json(counters_path)
            if counter_data.get("completed") is not True:
                raise RuntimeError(f"M={m_value} training worker did not complete")
            if int(counter_data.get("optimizer_steps", -1)) != expected_updates:
                raise RuntimeError(
                    f"M={m_value} performed {counter_data.get('optimizer_steps')} "
                    f"optimizer updates; expected {expected_updates}")

        checkpoints = sorted(
            checkpoint_dir.glob("checkpoint_*P6*.pt"),
            key=lambda path: path.stat().st_mtime_ns)
        if not checkpoints:
            raise FileNotFoundError(f"no final P6 checkpoint found in {checkpoint_dir}")
        checkpoint_path = checkpoints[-1]
        if not evaluation_path.is_file():
            command = [
                sys.executable, str(ROOT / "tools/remote_free_run_eval.py"),
                "--config", str(config_path),
                "--data", str(profile_path),
                "--checkpoint", str(checkpoint_path),
                "--output", str(evaluation_path),
                "--split", "val",
                "--max-samples", str(args.max_samples),
                "--rollout", str(args.rollout),
                "--sde-samples", str(args.diagnostic_samples),
                "--encoded-residual-sigma-min", str(args.sigma_min),
                "--device", "cuda",
                "--seed", str(args.seed),
                "--tderica", str(args.tderica.resolve()),
            ]
            _run_command(command, run_dir / "evaluation.log")
        evaluation = _load_json(evaluation_path)
        _validate_evaluation(
            evaluation,
            diagnostic_samples=args.diagnostic_samples,
            expected_config_sha256=base_protocol["model_config_sha256"],
        )
        validation = _validation_contract(evaluation)
        if validation_reference is None:
            validation_reference = validation
        elif validation != validation_reference:
            raise RuntimeError(
                f"M={m_value} evaluated different validation windows, IDs, "
                "or skipped rows; refusing a cross-M comparison")

        groups = _group_metrics(evaluation)
        run = {
            "M": m_value,
            "dt_s": 15.0 / m_value,
            "optimizer_steps": int(counter_data["optimizer_steps"]),
            "latent_transition_calls": int(
                counter_data["latent_transition_calls"]),
            "latent_transition_evaluations": int(
                counter_data["latent_transition_evaluations"]),
            "cuda_peak_memory_allocated_bytes": counter_data.get(
                "cuda_peak_memory_allocated_bytes"),
            "n_validation_samples": len(evaluation["samples"]),
            "n_skipped_validation_samples": int(evaluation.get("n_skipped", 0)),
            "S_train": 8,
            "S_diagnostic": int(evaluation["sde_samples"]),
            "groups": groups,
            "sample_ids": validation["sample_ids"],
            "validation_window_sha256": validation["window_sha256"],
            "checkpoint": str(checkpoint_path),
            "training_counters": str(counters_path),
            "evaluation": str(evaluation_path),
        }
        _write_json(metadata_path, {
            **run,
            "status": "complete",
            "protocol_fingerprint": run_fingerprint,
            "finished_unix_time": time.time(),
            "data_profile": str(profile_path),
        })
        summary["validation_contract"] = validation_reference
        summary["runs"].append(run)
        _write_summary(output_dir, summary)
        print(
            f"[complete] M={m_value} dt={15.0 / m_value:g}s "
            f"updates={run['optimizer_steps']} "
            f"latent_transition_evaluations="
            f"{run['latent_transition_evaluations']} "
            f"validation={run['n_validation_samples']} "
            f"output={evaluation_path}",
            flush=True,
        )

    if len(summary["runs"]) != len(args.m_values):
        raise RuntimeError("not all requested M values completed")
    protocol["run_status"] = "complete"
    summary["protocol"] = protocol
    summary["run_status"] = "complete"
    _write_summary(output_dir, summary)
    _write_json(output_dir / "protocol.json", protocol)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/species/c_elegans_unified_sde.json")
    parser.add_argument("--base-profile", type=Path,
                        default=ROOT / "configs/data/c_elegans_toyoshima_component_sde_path_calibrated.json")
    parser.add_argument("--data-profile", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "temporal_refinement_m_sweep")
    parser.add_argument("--m-values", type=int, nargs="+", default=list(M_GRID))
    parser.add_argument("--phase-steps", type=int, default=3000)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--rollout", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diagnostic-samples", type=int, choices=(32, 64), default=32)
    parser.add_argument("--sigma-min", type=float, default=1e-6)
    parser.add_argument("--tderica", type=Path, default=ROOT.parent / "TDE-RICA")
    parser.add_argument("--counter-output", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--log-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.worker:
        if (args.data_profile is None or args.counter_output is None
                or args.log_dir is None or args.checkpoint_dir is None):
            raise ValueError("worker mode is missing its training paths")
        _train_worker(args)
    else:
        _run(args)


if __name__ == "__main__":
    main()
