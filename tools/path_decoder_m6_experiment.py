#!/usr/bin/env python3
"""Run the fixed-budget M6 endpoint/path decoder by effective-batch 2x2."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "tools"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import temporal_refinement_m_sweep as sweep

M_VALUE = 6
WINDOW_SECONDS = 15.0
ARM_MATRIX = {
    "path_b1": {"decoder_mode": "causal_path", "B_eff": 1},
    "endpoint_b1": {"decoder_mode": "endpoint", "B_eff": 1},
    "endpoint_b4": {"decoder_mode": "endpoint", "B_eff": 4},
    "path_b4": {"decoder_mode": "causal_path", "B_eff": 4},
}
ARM_ORDER = tuple(ARM_MATRIX)
SIGREG_PHASE_OVERRIDES = {
    "Stage 1 P1: Encoder Alignment & MoE Priming": 0.0,
    "Stage 1 P2: Dissipation Constraint": 0.0,
}

HISTORICAL_M6 = {
    "arm": "historical_m6_b1_segments",
    "decoder_mode": "segments",
    "B_eff": 1,
    "D_kernel": 1.7455468400406118,
    "path_energy_score": 0.7006050944328308,
    "path_autocorrelation_mse": 0.048853613436222076,
    "pooled_sample_w1": 0.5543977754077618,
    "P_f": 1.3746784321843246,
    "P_D": 3.2427490461515998,
    "sample_ids": ["toyoshima_salt__10", "toyoshima_salt__4"],
    "validation_window_sha256": [
        "44fd141b347c5e66c83c10f0dc8b8c634b55102b6745759f626030df1935bbe3",
        "7eb7bae54b294665729e54ce61021f797aac8449279725d79c17db71f503c129",
    ],
    "n_validation_samples": 2,
    "note": "Historical M6 run decoded each latent substep into a contiguous frame segment; it was not endpoint-only.",
}
EXPECTED_VALIDATION_CONTRACT = {
    "sample_ids": ["toyoshima_salt__10", "toyoshima_salt__4"],
    "window_sha256": [
        "44fd141b347c5e66c83c10f0dc8b8c634b55102b6745759f626030df1935bbe3",
        "7eb7bae54b294665729e54ce61021f797aac8449279725d79c17db71f503c129",
    ],
    "skipped_sample_ids": [],
}
def _validate_validation_contract(contract: Dict[str, Any]) -> None:
    if contract != EXPECTED_VALIDATION_CONTRACT:
        raise RuntimeError(
            "validation windows or skipped rows differ from the frozen contract")




def _read_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    sweep._write_json(path, value)


def _write_counter_snapshot(path: Path, counters: Dict[str, Any]) -> None:
    sweep._write_json_atomic(path, counters)


def _resumable_checkpoint(
    counters: Dict[str, Any],
    checkpoint_dir: Path,
) -> Path | None:
    resume = counters.get("resume_checkpoint")
    if not isinstance(resume, dict):
        return None
    filename = resume.get("file")
    if (not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.startswith("checkpoint_")
            or not filename.endswith(".pt")
            or not isinstance(resume.get("phase"), str)
            or type(resume.get("step")) is not int
            or resume["step"] != 3000):
        return None
    phase_number = next(
        (number for number in range(1, 7)
         if f" P{number}:" in resume["phase"]),
        None,
    )
    try:
        optimizer_steps = int(counters.get("optimizer_steps", -1))
    except (TypeError, ValueError):
        return None
    if phase_number is None or optimizer_steps != phase_number * 3000:
        return None
    checkpoint = checkpoint_dir / filename
    if not checkpoint.is_file():
        return None
    if counters.get("deepspeed_enabled") is True:
        ds_name = resume.get("deepspeed_checkpoint")
        ds_hash = resume.get("deepspeed_checkpoint_sha256")
        expected_ds_name = checkpoint.stem + "_ds"
        ds_path = checkpoint_dir / expected_ds_name
        if (ds_name != expected_ds_name
                or not ds_path.is_dir()
                or not any(item.is_file() for item in ds_path.rglob("*"))
                or sweep._directory_sha256(ds_path) != ds_hash):
            return None
    elif resume.get("deepspeed_checkpoint") is not None:
        return None
    return checkpoint


def _runtime_source_hashes(tderica: Path) -> Dict[str, str]:
    excluded_parts = {
        ".git", ".slim", ".venv", "__pycache__", "env", "tests", "venv"}
    hashes = {}
    for source_root, prefix in ((ROOT, "project"), (tderica, "TDE-RICA")):
        for path in sorted(source_root.rglob("*.py")):
            relative = path.relative_to(source_root)
            if any(part in excluded_parts or part.startswith(".")
                   for part in relative.parts):
                continue
            hashes[f"{prefix}/{relative.as_posix()}"] = sweep._sha256_file(path)
    if not hashes:
        raise RuntimeError("no runtime Python sources were fingerprinted")
    return hashes


def _validate_inputs(config: Dict[str, Any], profile: Dict[str, Any]) -> None:
    features = config.get("features", {})
    if features.get("transition_mode") != "sde":
        raise ValueError("the M6 decoder experiment requires transition_mode='sde'")
    if int(features.get("stochastic_samples", 0)) != 8:
        raise ValueError("S_train must remain 8")
    if float(profile.get("seq_seconds", 0.0)) != WINDOW_SECONDS:
        raise ValueError("the experiment requires fixed 15-second windows")
    if int(profile.get("future_steps", 0)) != 8:
        raise ValueError("the experiment requires eight future windows")
    if int(profile.get("rollout_steps", 0)) != 8:
        raise ValueError("the experiment requires an eight-window rollout")
    if profile.get("return_next_step_targets") is not True:
        raise ValueError("the fixed future-window target contract must remain enabled")
    if profile.get("control_reduction") != "resample":
        raise ValueError("the aligned-control resampling contract must remain enabled")
    for key, expected in sweep.EXPECTED_PATH_WEIGHTS.items():
        if float(profile.get(key, float("nan"))) != expected:
            raise ValueError(
                f"path-loss weight {key} changed: expected {expected}, "
                f"got {profile.get(key)!r}")
    if not profile.get("root"):
        raise ValueError("the data profile must define a data root")
    if int(profile.get("seed", 0)) != 0:
        raise ValueError("the fixed M6 validation split requires seed 0")


def _build_arm_inputs(
    *,
    arm: str,
    base_config: Dict[str, Any],
    base_profile: Dict[str, Any],
    profile_source: Path,
    arm_dir: Path,
    seed: int,
) -> tuple[Path, Path, Dict[str, Any]]:
    spec = ARM_MATRIX[arm]
    config = copy.deepcopy(base_config)
    config.setdefault("features", {})["observation_decoder_mode"] = (
        spec["decoder_mode"])
    config_path = arm_dir / "model_config.json"
    profile_path = arm_dir / "data_profile.json"

    profile = copy.deepcopy(base_profile)
    sweep._resolve_profile_paths(profile, profile_source)
    profile["latent_substeps_per_window"] = M_VALUE
    profile["batch_size"] = int(spec["B_eff"])
    profile["seed"] = int(profile.get("seed", 0))
    if spec["B_eff"] == 4:
        profile["sigreg_phase_overrides"] = dict(SIGREG_PHASE_OVERRIDES)

    profile["loader_seed"] = int(seed)
    profile["control_note"] = (
        "Fixed M6 endpoint-versus-causal-path decoder comparison. Each nominal "
        "15-second window uses six Euler-Maruyama steps (dt=2.5 seconds); "
        "per-recording dt and existing aligned-control resampling remain "
        "authoritative. B_eff is the physical DataLoader batch size."
    )
    _validate_inputs(config, profile)
    if type(profile["batch_size"]) is not int or profile["batch_size"] not in (1, 4):
        raise ValueError("M6 factorial arms require physical batch size 1 or 4")
    if not Path(profile["root"]).is_dir():
        raise FileNotFoundError(f"data root does not exist: {profile['root']}")
    channel_order = profile.get("channel_order_file")
    if channel_order and not Path(channel_order).is_file():
        raise FileNotFoundError(f"channel order file does not exist: {channel_order}")

    arm_dir.mkdir(parents=True, exist_ok=True)
    _write_json(config_path, config)
    _write_json(profile_path, profile)
    return config_path, profile_path, profile


def _gate_report(groups: Dict[str, Any]) -> Dict[str, Any]:
    state = groups["state_dynamics"]
    path = groups["path"]
    distribution = groups["distribution"]
    latent = groups["latent_stochasticity"]
    d_kernel = state["D_kernel_tderica"]
    acf = path["autocorrelation_mse"]
    es = path["energy_score"]
    w1 = distribution["pooled_sample_wasserstein1"]
    return {
        "D_kernel_lt_1_745": d_kernel is not None and d_kernel < 1.745,
        "D_kernel_at_least_5pct_below_historical": (
            d_kernel is not None
            and d_kernel <= HISTORICAL_M6["D_kernel"] * 0.95),
        "D_kernel_at_least_10pct_below_historical": (
            d_kernel is not None
            and d_kernel <= HISTORICAL_M6["D_kernel"] * 0.90),
        "path_acf_lt_0_0489": acf is not None and acf < 0.0489,
        "path_acf_at_or_below_m1_reference": (
            acf is not None and acf <= 0.03969789110124111),
        "path_energy_score_not_above_historical_m6": (
            es is not None and es <= HISTORICAL_M6["path_energy_score"]),
        "pooled_w1_not_above_historical_m6": (
            w1 is not None and w1 <= HISTORICAL_M6["pooled_sample_w1"]),
        "P_f_and_P_D_reported": (
            latent["P_f_drift_power"] is not None
            and latent["P_D_trace_q"] is not None),
    }


def _evaluation_reusable(
    prior_status: str,
    training_complete: bool,
    evaluation_exists: bool,
) -> bool:
    return (
        prior_status == "complete"
        and training_complete
        and evaluation_exists)


def _factorial_contrasts(runs: list[Dict[str, Any]]) -> Dict[str, Any]:
    by_arm = {run["arm"]: run for run in runs}
    contrasts: Dict[str, Any] = {}
    metrics = (
        ("D_kernel_tderica", "state_dynamics", "D_kernel_tderica"),
        ("path_energy_score", "path", "energy_score"),
        ("path_autocorrelation_mse", "path", "autocorrelation_mse"),
        ("pooled_sample_w1", "distribution", "pooled_sample_wasserstein1"),
        ("P_f", "latent_stochasticity", "P_f_drift_power"),
        ("P_D", "latent_stochasticity", "P_D_trace_q"),
    )
    for batch, endpoint_arm, path_arm in (
            (1, "endpoint_b1", "path_b1"),
            (4, "endpoint_b4", "path_b4")):
        if endpoint_arm not in by_arm or path_arm not in by_arm:
            continue
        endpoint = by_arm[endpoint_arm]["groups"]
        path = by_arm[path_arm]["groups"]
        contrasts[f"path_minus_endpoint_b{batch}"] = {
            name: (
                None if endpoint[group][metric] is None
                or path[group][metric] is None
                else path[group][metric] - endpoint[group][metric])
            for name, group, metric in metrics
        }
    for mode, b1_arm, b4_arm in (
            ("endpoint", "endpoint_b1", "endpoint_b4"),
            ("causal_path", "path_b1", "path_b4")):
        if b1_arm not in by_arm or b4_arm not in by_arm:
            continue
        b1 = by_arm[b1_arm]["groups"]
        b4 = by_arm[b4_arm]["groups"]
        contrasts[f"b4_minus_b1_{mode}"] = {
            name: (
                None if b1[group][metric] is None or b4[group][metric] is None
                else b4[group][metric] - b1[group][metric])
            for name, group, metric in metrics
        }
    return contrasts


def _summary_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# M6 endpoint versus causal-path decoder",
        "",
        f"Run status: {summary.get('run_status', 'unknown')}.",
        "Validation is descriptive: two held-out windows; no inferential claim.",
        "",
        "| Decoder | B_eff | Updates | Transition evals | N val | D_kernel | Path ES | Path ACF MSE | Pooled W1 | P_f | P_D |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in summary.get("runs", []):
        groups = run["groups"]
        lines.append(
            f"| {run['decoder_mode']} | {run['B_eff']} | "
            f"{run['optimizer_steps']} | {run['latent_transition_evaluations']} | "
            f"{run['n_validation_samples']} | "
            f"{_format(groups['state_dynamics']['D_kernel_tderica'])} | "
            f"{_format(groups['path']['energy_score'])} | "
            f"{_format(groups['path']['autocorrelation_mse'])} | "
            f"{_format(groups['distribution']['pooled_sample_wasserstein1'])} | "
            f"{_format(groups['latent_stochasticity']['P_f_drift_power'])} | "
            f"{_format(groups['latent_stochasticity']['P_D_trace_q'])} |")
    lines.extend(["", "## Historical M6 reference", ""])
    lines.append(
        "The recorded M6/B_eff=1 result is the existing per-substep segment "
        "decoder, not endpoint-only; it is contextual and not one of the four "
        "factorial cells.")
    lines.append(
        f"Historical metrics: D_kernel={_format(HISTORICAL_M6['D_kernel'])}, "
        f"path ES={_format(HISTORICAL_M6['path_energy_score'])}, "
        f"path ACF MSE={_format(HISTORICAL_M6['path_autocorrelation_mse'])}, "
        f"pooled W1={_format(HISTORICAL_M6['pooled_sample_w1'])}, "
        f"P_f={_format(HISTORICAL_M6['P_f'])}, "
        f"P_D={_format(HISTORICAL_M6['P_D'])}.")
    lines.append("")
    lines.append("## Success gates")
    lines.append("")
    lines.append(
        f"D_kernel <1.745; material targets ≤"
        f"{_format(HISTORICAL_M6['D_kernel'] * 0.95)} (5%) and ≤"
        f"{_format(HISTORICAL_M6['D_kernel'] * 0.90)} (10%). "
        "Path ACF MSE <0.0489; aspirational ≤0.0396979. "
        "Path ES and pooled W1 should not exceed their historical M6 values.")
    lines.append("")
    lines.append("## Factorial contrasts (path minus endpoint; B4 minus B1)")
    lines.append("")
    for name, contrast in summary.get("factorial_contrasts", {}).items():
        lines.append(f"- `{name}`: " + ", ".join(
            f"{metric}={_format(value)}" for metric, value in contrast.items()))
    lines.append("")
    lines.append(
        "B_eff=4 uses four physical examples per optimizer update; this is not "
        "compute-matched. P_f/P_D are reported without a prespecified stability "
        "threshold.")
    lines.append("")
    return "\n".join(lines)


def _format(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.6g}"


def _write_summary(output_dir: Path, summary: Dict[str, Any]) -> None:
    summary["factorial_contrasts"] = _factorial_contrasts(summary["runs"])
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(_summary_markdown(summary))


def _run_worker(args: argparse.Namespace) -> None:
    sweep._train_worker(args)

def _run(args: argparse.Namespace) -> None:
    if tuple(args.arms) != ARM_ORDER:
        raise ValueError(f"the full four-arm factorial is required: {ARM_ORDER}")
    if (args.phase_steps != 3000 or args.seed != 42
            or args.diagnostic_samples != 32 or args.rollout != 8
            or args.sigma_min != 1e-6 or args.max_samples != 10000):
        raise ValueError(
            "the requested protocol fixes 3000 steps per phase, seed 42, "
            "S_diagnostic=32, rollout=8, sigma_min=1e-6, and max_samples=10000")
    if not args.tderica.is_dir():
        raise FileNotFoundError(f"TDE-RICA source root does not exist: {args.tderica}")
    if not args.config.is_file() or not args.base_profile.is_file():
        raise FileNotFoundError("model config or calibrated data profile is missing")

    base_config = _read_json(args.config)
    base_profile = _read_json(args.base_profile)
    _validate_inputs(base_config, base_profile)
    if int(args.rollout) != int(base_profile["rollout_steps"]):
        raise ValueError("evaluation rollout must match the eight-window profile")
    budgets = sweep._phase_budgets(args.phase_steps)
    expected_updates = sum(count for _, count in budgets)
    if expected_updates != 18000:
        raise RuntimeError(
            f"the full protocol requires 18,000 optimizer updates, got {expected_updates}")

    base_profile_sha256 = sweep._sha256_file(args.base_profile)
    base_model_config_sha256 = sweep._sha256_file(args.config)
    runtime_source_hashes = _runtime_source_hashes(args.tderica)
    runtime_source_fingerprint = sweep._canonical_hash(runtime_source_hashes)
    output_dir = args.output_dir.resolve()
    protocol_path = output_dir / "protocol.json"
    if protocol_path.exists():
        prior_protocol = _read_json(protocol_path)
        if (prior_protocol.get("base_profile_sha256") != base_profile_sha256
                or prior_protocol.get("base_model_config_sha256")
                != base_model_config_sha256
                or prior_protocol.get("runtime_source_fingerprint")
                != runtime_source_fingerprint):
            raise RuntimeError(
                "existing output uses different inputs or runtime sources")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite unrecognized experiment output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, Dict[str, Any]] = {}
    for arm in ARM_ORDER:
        arm_dir = output_dir / "arms" / arm
        config_path, profile_path, _ = _build_arm_inputs(
            arm=arm,
            base_config=base_config,
            base_profile=base_profile,
            profile_source=args.base_profile,
            arm_dir=arm_dir,
            seed=args.seed,
        )
        generated[arm] = {
            "dir": arm_dir,
            "config_path": config_path,
            "profile_path": profile_path,
            "config_sha256": sweep._sha256_file(config_path),
            "profile_sha256": sweep._sha256_file(profile_path),
        }

    static_protocol = {
        "name": "path_decoder_m6_experiment",
        "run_status": "in_progress",
        "run_kind": "full_budget_factorial",
        "hypothesis": (
            "At fixed M6, compare endpoint-only window decoding with a latent "
            "substep path readout using fixed frame allocation/resampling and "
            "a shared three-tap causal temporal convolution."),
        "M": M_VALUE,
        "window_seconds": WINDOW_SECONDS,
        "nominal_dt_seconds": WINDOW_SECONDS / M_VALUE,
        "forecast_horizons": int(base_profile["rollout_steps"]),
        "S_train": int(base_config["features"]["stochastic_samples"]),
        "S_diagnostic": args.diagnostic_samples,
        "arm_order": list(args.arms),
        "arms": {
            arm: {
                **ARM_MATRIX[arm],
                "physical_batch_size": ARM_MATRIX[arm]["B_eff"],
                "gradient_accumulation": 1,
                "observation_decoder_mode": ARM_MATRIX[arm]["decoder_mode"],
                "sigreg_phase_overrides": (
                    dict(SIGREG_PHASE_OVERRIDES)
                    if ARM_MATRIX[arm]["B_eff"] == 4 else {}),
            }
            for arm in args.arms
        },
        "optimizer_updates_per_arm": expected_updates,
        "phase_budgets": [
            {"phase": name, "optimizer_updates": count}
            for name, count in budgets],
        "seed": args.seed,
        "split_seed": int(base_profile.get("seed", 0)),
        "loader_seed": args.seed,
        "randomness_policy": (
            "Each arm starts from the same seed family; no common-random-number "
            "coupling is claimed."),
        "validation_split": "val",
        "expected_validation_contract": EXPECTED_VALIDATION_CONTRACT,
        "path_loss_weights": dict(sweep.EXPECTED_PATH_WEIGHTS),
        "observation_operator": (
            "Eight 15-second future-window targets and aligned-control "
            "resampling remain fixed. Endpoint mode decodes z_M over the full "
            "window. Causal-path mode decodes each z_m to its deterministic "
            "frame segment, concatenates on the original frame grid, then "
            "applies a channel-shared causal three-tap convolution."),
        "calcium_biophysics": "none added; sensor_emission remains disabled",
        "transformer": "none added",
        "batch_contract": (
            "B_eff is the physical DataLoader batch size (1 or 4); variable "
            "time lengths use the existing species collator padding and masks."),
        "sigreg_policy": (
            "Weak-SIGReg sees observed-context batches only. B_eff=1 returns "
            "exactly zero for N<2; B_eff=4 arms explicitly set P1/P2 weights "
            "to zero to match, while the path-calibrated override clears it "
            "in P3-P6."),
        "compute_matching": (
            "deferred; B_eff=4 processes four examples per optimizer update "
            "and is not compute-matched to B_eff=1"),
        "historical_m6_reference": HISTORICAL_M6,
        "success_criteria": {
            "D_kernel_strict_threshold": "<1.745",
            "D_kernel_material_targets": {
                "5pct_below_historical_max": HISTORICAL_M6["D_kernel"] * 0.95,
                "10pct_below_historical_max": HISTORICAL_M6["D_kernel"] * 0.90,
            },
            "path_acf_strict_threshold": "<0.0489",
            "path_acf_aspirational_max": 0.03969789110124111,
            "path_energy_score_not_above_historical_max": (
                HISTORICAL_M6["path_energy_score"]),
            "pooled_w1_not_above_historical_max": (
                HISTORICAL_M6["pooled_sample_w1"]),
            "P_f_P_D": "report and inspect stability; no numerical gate",
            "validation_scope": "two windows; descriptive only",
        },
        "base_profile_sha256": base_profile_sha256,
        "base_model_config_sha256": base_model_config_sha256,
        "runtime_source_fingerprint": runtime_source_fingerprint,
        "runtime_source_file_count": len(runtime_source_hashes),
        "max_validation_samples": args.max_samples,
        "encoded_residual_sigma_min": args.sigma_min,
        "checkpoint_initialization": "fresh scratch initialization per arm",
        "optimizer_checkpointing": (
            "Native PyTorch optimizer state when DeepSpeed is unavailable; "
            "otherwise a DeepSpeed engine checkpoint paired with the atomic "
            "model/RNG checkpoint."),
        "resume_policy": (
            "Resume only from the latest successfully written phase checkpoint; "
            "restore model, optimizer, RNG and cumulative counters, and retrain "
            "only updates after that boundary."),
        "resume_randomness_note": (
            "Restore Python, NumPy, Torch, and main-process loader, sampler "
            "and dataset generator states. Persistent-worker Python/NumPy/"
            "Torch and dataset RNG states are not captured; replacement "
            "workers restart their streams, so continuation is not bitwise "
            "identical across sessions."),
    }
    experiment_fingerprint = sweep._canonical_hash(static_protocol)
    protocol_path = output_dir / "protocol.json"
    summary_path = output_dir / "summary.json"
    if protocol_path.exists():
        protocol = _read_json(protocol_path)
        if protocol.get("experiment_fingerprint") != experiment_fingerprint:
            raise RuntimeError(
                "existing output uses another protocol; use a new --output-dir")
        summary = _read_json(summary_path)
    else:
        protocol = {
            **static_protocol,
            "experiment_fingerprint": experiment_fingerprint,
            "completed_arms": [],
        }
        summary = {
            "run_status": "in_progress",
            "experiment_fingerprint": experiment_fingerprint,
            "runs": [],
            "historical_reference": HISTORICAL_M6,
            "validation_contract": None,
        }
        _write_json(protocol_path, protocol)
        _write_summary(output_dir, summary)

    if summary.get("experiment_fingerprint") != experiment_fingerprint:
        raise RuntimeError("existing summary uses another experiment protocol")
    completed_from_summary = [
        run.get("arm") for run in summary.get("runs", [])]
    expected_status = (
        "complete" if completed_from_summary == list(args.arms)
        else "in_progress")
    if (protocol.get("arm_order") != list(args.arms)
            or protocol.get("completed_arms") != completed_from_summary
            or protocol.get("run_status") != expected_status
            or summary.get("run_status") != expected_status):
        raise RuntimeError(
            "existing protocol and summary disagree on factorial progress")
    if completed_from_summary != list(args.arms[:len(completed_from_summary)]):
        raise RuntimeError(
            f"existing summary has an invalid completed-arm prefix: "
            f"{completed_from_summary}")
    runs_by_arm = {run["arm"]: run for run in summary.get("runs", [])}
    protocol["completed_arms"] = completed_from_summary
    protocol["run_status"] = (
        "complete" if completed_from_summary == list(args.arms)
        else "in_progress")
    summary["run_status"] = protocol["run_status"]
    _write_summary(output_dir, summary)
    _write_json(protocol_path, protocol)
    for arm in args.arms:
        if arm in runs_by_arm:
            continue
        spec = ARM_MATRIX[arm]
        paths = generated[arm]
        arm_dir = paths["dir"]
        counter_path = arm_dir / "training_counters.json"
        evaluation_path = arm_dir / "evaluation.json"
        checkpoint_dir = arm_dir / "checkpoints"
        log_dir = arm_dir / "logs"
        metadata_path = arm_dir / "run_metadata.json"
        arm_fingerprint = sweep._canonical_hash({
            "experiment_fingerprint": experiment_fingerprint,
            "arm": arm,
            "decoder_mode": spec["decoder_mode"],
            "B_eff": spec["B_eff"],
            "config_sha256": paths["config_sha256"],
            "profile_sha256": paths["profile_sha256"],
        })
        prior_metadata = (
            _read_json(metadata_path) if metadata_path.exists() else {})
        if (prior_metadata
                and prior_metadata.get("protocol_fingerprint")
                != arm_fingerprint):
            raise RuntimeError(f"arm {arm} artifacts use another protocol")

        _write_json(metadata_path, {
            "arm": arm,
            "M": M_VALUE,
            "decoder_mode": spec["decoder_mode"],
            "B_eff": spec["B_eff"],
            "status": "training",
            "protocol_fingerprint": arm_fingerprint,
            "started_unix_time": prior_metadata.get(
                "started_unix_time", time.time()),
            "config_sha256": paths["config_sha256"],
            "profile_sha256": paths["profile_sha256"],
            "data_profile": str(paths["profile_path"]),
            "model_config": str(paths["config_path"]),
            "counter_path": str(counter_path),
        })

        counters = _read_json(counter_path) if counter_path.exists() else {}
        resume_checkpoint_path = _resumable_checkpoint(counters, checkpoint_dir)
        if (int(counters.get("optimizer_steps", 0)) > 0
                and resume_checkpoint_path is None):
            raise RuntimeError(
                f"arm {arm} has cumulative updates but no validated "
                "phase-boundary checkpoint; refusing to discard its training state")
        checkpoints = sorted(
            checkpoint_dir.glob("checkpoint_*P6*.pt")
            if checkpoint_dir.exists() else [],
            key=lambda path: path.stat().st_mtime_ns)
        training_complete = (
            counters.get("completed") is True
            and int(counters.get("optimizer_steps", -1)) == expected_updates
            and bool(checkpoints))
        evaluation_reusable = _evaluation_reusable(
            prior_metadata.get("status"),
            training_complete,
            evaluation_path.is_file(),
        )
        if not evaluation_reusable:
            evaluation_path.unlink(missing_ok=True)
        if not training_complete:
            if resume_checkpoint_path is None:
                counter_path.unlink(missing_ok=True)
                counters = {}
            child_env = os.environ.copy()
            child_env["PYTHONHASHSEED"] = str(args.seed)
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker",
                "--config", str(paths["config_path"]),
                "--data-profile", str(paths["profile_path"]),
                "--phase-steps", str(args.phase_steps),
                "--seed", str(args.seed),
                "--counter-output", str(counter_path),
                "--log-dir", str(log_dir),
                "--checkpoint-dir", str(checkpoint_dir),
            ]
            if resume_checkpoint_path is not None:
                command.extend([
                    "--resume-checkpoint", str(resume_checkpoint_path.resolve()),
                ])
            sweep._run_command(command, arm_dir / "training.log", env=child_env)
            counters = _read_json(counter_path)
            if counters.get("completed") is not True:
                raise RuntimeError(f"arm {arm} training did not complete")
            if int(counters.get("optimizer_steps", -1)) != expected_updates:
                raise RuntimeError(
                    f"arm {arm} performed {counters.get('optimizer_steps')} "
                    f"optimizer updates; expected {expected_updates}")
            checkpoints = sorted(
                checkpoint_dir.glob("checkpoint_*P6*.pt"),
                key=lambda path: path.stat().st_mtime_ns)
            if not checkpoints:
                raise FileNotFoundError(f"arm {arm} has no final P6 checkpoint")

        checkpoint_path = checkpoints[-1]
        if not evaluation_path.is_file():
            command = [
                sys.executable, str(ROOT / "tools/remote_free_run_eval.py"),
                "--config", str(paths["config_path"]),
                "--data", str(paths["profile_path"]),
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
            sweep._run_command(command, arm_dir / "evaluation.log")
        evaluation = _read_json(evaluation_path)
        sweep._validate_evaluation(
            evaluation,
            diagnostic_samples=args.diagnostic_samples,
            expected_config_sha256=paths["config_sha256"],
        )
        validation = sweep._validation_contract(evaluation)
        _validate_validation_contract(validation)
        groups = sweep._group_metrics(evaluation)
        run = {
            "arm": arm,
            "M": M_VALUE,
            "dt_s": WINDOW_SECONDS / M_VALUE,
            "decoder_mode": spec["decoder_mode"],
            "B_eff": spec["B_eff"],
            "optimizer_steps": int(counters["optimizer_steps"]),
            "latent_transition_calls": int(
                counters["latent_transition_calls"]),
            "latent_transition_evaluations": int(
                counters["latent_transition_evaluations"]),
            "cuda_peak_memory_allocated_bytes": counters.get(
                "cuda_peak_memory_allocated_bytes"),
            "deepspeed_enabled": bool(
                counters.get("deepspeed_enabled", False)),
            "S_train": 8,
            "S_diagnostic": int(evaluation["sde_samples"]),
            "n_validation_samples": len(evaluation["samples"]),
            "n_skipped_validation_samples": int(
                evaluation.get("n_skipped", 0)),
            "sample_ids": validation["sample_ids"],
            "validation_window_sha256": validation["window_sha256"],
            "groups": groups,
            "gate_report": _gate_report(groups),
            "protocol_fingerprint": arm_fingerprint,
            "config_sha256": paths["config_sha256"],
            "profile_sha256": paths["profile_sha256"],
            "checkpoint": str(checkpoint_path),
            "training_counters": str(counter_path),
            "evaluation": str(evaluation_path),
        }
        run["run_status"] = "complete"
        _write_json(metadata_path, {
            **run,
            "status": "complete",
            "finished_unix_time": time.time(),
            "data_profile": str(paths["profile_path"]),
            "model_config": str(paths["config_path"]),
        })
        summary["runs"].append(run)
        runs_by_arm[arm] = run
        protocol["completed_arms"] = [
            name for name in args.arms if name in runs_by_arm]
        protocol["run_status"] = (
            "complete" if len(protocol["completed_arms"]) == len(args.arms)
            else "in_progress")
        summary["run_status"] = protocol["run_status"]
        summary["validation_contract"] = validation
        _write_summary(output_dir, summary)
        _write_json(protocol_path, protocol)
        print(
            f"[complete] arm={arm} B_eff={spec['B_eff']} "
            f"updates={run['optimizer_steps']} "
            f"transition_evaluations={run['latent_transition_evaluations']} "
            f"validation={run['n_validation_samples']}", flush=True)
    if len(summary["runs"]) != len(args.arms):
        raise RuntimeError("not all four M6 decoder arms completed")
    summary["run_status"] = "complete"
    protocol["completed_arms"] = list(args.arms)
    protocol["run_status"] = "complete"
    _write_summary(output_dir, summary)
    _write_json(protocol_path, protocol)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/species/c_elegans_unified_sde.json")
    parser.add_argument("--base-profile", type=Path,
                        default=ROOT / "configs/data/c_elegans_toyoshima_component_sde_path_calibrated.json")
    parser.add_argument("--data-profile", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "path_decoder_m6_experiment")
    parser.add_argument("--arms", nargs="+", choices=ARM_ORDER,
                        default=list(ARM_ORDER))
    parser.add_argument("--phase-steps", type=int, default=3000)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--rollout", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diagnostic-samples", type=int, choices=(32, 64), default=32)
    parser.add_argument("--sigma-min", type=float, default=1e-6)
    parser.add_argument("--tderica", type=Path, default=ROOT.parent / "TDE-RICA")
    parser.add_argument("--counter-output", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--log-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.worker:
        if (args.data_profile is None or args.counter_output is None
                or args.log_dir is None or args.checkpoint_dir is None):
            raise ValueError("worker mode is missing its training paths")
        _run_worker(args)
    else:
        _run(args)


if __name__ == "__main__":
    main()
