"""CLI runner for Toyoshima H6 frozen six-macro-step rollout preflight, verification, and execution."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core

SOURCE_FILES = (
    "h6_core.py",
    "runner.py",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def source_file_hashes() -> tuple[dict[str, str], str]:
    hashes = {name: h6_core.sha256_file(ROUND_DIR / name) for name in SOURCE_FILES}
    return hashes, h6_core.canonical_sha256(hashes)


def _new_stamp_dir(parent: Path, prefix: str, source_sha: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = parent / f"{prefix}_{stamp}_{source_sha[:10]}"
    if target.exists():
        raise h6_core.H6Failure(f"create-only directory already exists: {target}", "artifact_collision")
    target.mkdir(parents=True, exist_ok=False)
    return target


def _write_json_create_only(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    try:
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise h6_core.H6Failure(f"create-only file already exists: {path}", "artifact_collision") from error


def _write_json_replace(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _write_npz_create_only(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            np.savez_compressed(handle, **{key: np.asarray(val) for key, val in arrays.items()})
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise h6_core.H6Failure(f"create-only NPZ already exists: {path}", "artifact_collision") from error


def _load_real_calcium_and_stimulus(protocol: Mapping[str, Any], preflight: Mapping[str, Any], record_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode real calcium array only after passed preflight and verification checks."""
    rec_proto = protocol["source_identity"]["records"][record_id]
    pref_rec = preflight["records"][record_id]
    sig_path = (h6_core.ROOT / rec_proto["processed_signal"]).resolve()
    stm_path = (h6_core.ROOT / rec_proto["stored_nominal_drive"]).resolve()
    if h6_core.sha256_file(sig_path) != pref_rec["files"]["signal"]["sha256"]:
        raise h6_core.H6Failure(f"calcium SHA mismatch before decode for record {record_id}", "source_identity_mismatch")
    if h6_core.sha256_file(stm_path) != pref_rec["files"]["stimulus"]["sha256"]:
        raise h6_core.H6Failure(f"stimulus SHA mismatch before decode for record {record_id}", "source_identity_mismatch")

    raw_sig = np.load(sig_path, allow_pickle=False)
    if list(raw_sig.shape) != list(rec_proto["shape_channel_first"]) or str(raw_sig.dtype) != "float32":
        raise h6_core.H6Failure(f"calcium shape/dtype changed before decode for record {record_id}", "source_header_failure")
    y = np.asarray(raw_sig.T, dtype=np.float64)
    del raw_sig

    raw_stm = np.load(stm_path, allow_pickle=False)
    if list(raw_stm.shape) != [1, 6000] or str(raw_stm.dtype) != "float32":
        raise h6_core.H6Failure(f"stimulus shape/dtype changed before decode for record {record_id}", "source_header_failure")
    u_nom = np.asarray(raw_stm[0], dtype=np.float64)
    del raw_stm

    if not np.isfinite(y).all() or not np.isfinite(u_nom).all():
        raise h6_core.H6Failure(f"decoded record {record_id} contains nonfinite values", "nonfinite_data")
    return y, u_nom


def cmd_preflight() -> int:
    hashes, source_sha = source_file_hashes()
    receipt = h6_core.run_preflight()
    receipt["generated_utc"] = utc_now()
    receipt["source_file_sha256"] = hashes
    receipt["source_bundle_sha256"] = source_sha

    out_dir = _new_stamp_dir(ROUND_DIR / "preflight", "preflight", source_sha)
    out_path = out_dir / "preflight.json"
    _write_json_create_only(out_path, receipt)
    _write_json_replace(ROUND_DIR / "latest_preflight.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "preflight_path": out_path.as_posix(),
        "real_calcium_payload_decoded": receipt["real_calcium_payload_decoded"],
        "h6_totals": {k: v["h6_origin_total"] for k, v in receipt["folds"].items()},
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_verify(preflight_path: Path) -> int:
    pref_path = preflight_path.resolve()
    preflight = h6_core.strict_json_load(pref_path)
    hashes, source_sha = source_file_hashes()
    protocol, protocol_sha = h6_core.load_protocol()
    if preflight.get("status") != "passed" or preflight.get("real_calcium_payload_decoded") is not False:
        raise h6_core.H6Failure("invalid or failed preflight receipt", "preflight_guard_failure")
    if preflight.get("protocol_sha256") != protocol_sha:
        raise h6_core.H6Failure("preflight protocol_sha256 differs from current protocol.json", "protocol_identity_mismatch")

    receipt = h6_core.run_verification()
    receipt["generated_utc"] = utc_now()
    receipt["source_file_sha256"] = hashes
    receipt["source_bundle_sha256"] = source_sha
    receipt["preflight_path"] = pref_path.as_posix()
    receipt["preflight_sha256"] = h6_core.sha256_file(pref_path)
    receipt["protocol_path"] = protocol["documents"]["card"]

    out_dir = _new_stamp_dir(ROUND_DIR / "verification", "verify", source_sha)
    out_path = out_dir / "verification_receipt.json"
    _write_json_create_only(out_path, receipt)
    _write_json_replace(ROUND_DIR / "latest_verification.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "verification_path": out_path.as_posix(),
        "real_calcium_payload_decoded": receipt["real_calcium_payload_decoded"],
        "controls_passed": {k: v["status"] for k, v in receipt["controls"].items()},
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_run(preflight_path: Path, verification_path: Path, execute: bool) -> int:
    if not execute:
        raise h6_core.H6Failure("real-data H6 execution requires explicit --execute flag", "execution_guard_failure")
    pref_path = preflight_path.resolve()
    ver_path = verification_path.resolve()
    preflight = h6_core.strict_json_load(pref_path)
    verification = h6_core.strict_json_load(ver_path)
    hashes, source_sha = source_file_hashes()
    protocol, protocol_sha = h6_core.load_protocol()

    for label, receipt, expected_schema in (
        ("preflight", preflight, "omp.toyoshima.rollout_h6_preflight.v1"),
        ("verification", verification, "omp.toyoshima.rollout_h6_verification.v1"),
    ):
        if receipt.get("schema") != expected_schema or receipt.get("status") != "passed":
            raise h6_core.H6Failure(f"{label} receipt is invalid or not passed", "execution_guard_failure")
        if receipt.get("real_calcium_payload_decoded") is not False:
            raise h6_core.H6Failure(f"{label} receipt did not preserve no-decode guarantee", "execution_guard_failure")
        if receipt.get("protocol_sha256") != protocol_sha or receipt.get("source_bundle_sha256") != source_sha:
            raise h6_core.H6Failure(f"{label} receipt hashes differ from current source/protocol", "execution_guard_failure")

    # Re-verify current disk sources before decoding calcium.
    fresh_preflight = h6_core.run_preflight()
    run_dir = _new_stamp_dir(ROUND_DIR / "runs", "rollout_h6", source_sha)

    record_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record_id in ("4", "6"):
        record_arrays[record_id] = _load_real_calcium_and_stimulus(protocol, fresh_preflight, record_id)

    task_summaries: dict[str, Any] = {}
    artifact_index: dict[str, Any] = {}
    for record_id, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{record_id}_fold_{fold}"
        fold_pref = fresh_preflight["folds"][key]
        param_path = Path(fold_pref["parameter_path"])
        npz_path = Path(fold_pref["b1_test_artifacts_path"])
        parameters = h6_core.strict_json_load(param_path)
        with np.load(npz_path, allow_pickle=False) as b1_npz:
            b1_arrays = {name: np.asarray(b1_npz[name]) for name in b1_npz.files}
        y, u_nom = record_arrays[record_id]
        summary, arrays = h6_core.evaluate_fold_h6(
            y_frames_by_channels=y,
            u_nom=u_nom,
            parameters=parameters,
            b1_test_arrays=b1_arrays,
            protocol=protocol,
            record_id=record_id,
            fold=fold,
            draws_per_block=h6_core.DRAWS_PER_BLOCK,
        )
        sum_path = run_dir / f"record_{record_id}_outer_{fold}_summary.json"
        arr_path = run_dir / f"record_{record_id}_outer_{fold}_h6_artifacts.npz"
        _write_json_create_only(sum_path, summary)
        _write_npz_create_only(arr_path, arrays)
        task_summaries[key] = summary
        artifact_index[key] = {
            "summary_path": sum_path.as_posix(),
            "summary_sha256": h6_core.sha256_file(sum_path),
            "artifacts_path": arr_path.as_posix(),
            "artifacts_sha256": h6_core.sha256_file(arr_path),
        }

    manifest = {
        "schema": "omp.toyoshima.rollout_h6_run_manifest.v1",
        "generated_utc": utc_now(),
        "protocol_path": h6_core.PROTOCOL_PATH.as_posix(),
        "protocol_sha256": protocol_sha,
        "source_file_sha256": hashes,
        "source_bundle_sha256": source_sha,
        "preflight_path": pref_path.as_posix(),
        "preflight_sha256": h6_core.sha256_file(pref_path),
        "verification_path": ver_path.as_posix(),
        "verification_sha256": h6_core.sha256_file(ver_path),
        "records_source_files": {r: fresh_preflight["records"][r]["files"] for r in ("4", "6")},
        "frozen_model_parameters": {k: {"path": v["parameter_path"], "sha256": v["parameter_sha256"]} for k, v in fresh_preflight["folds"].items()},
        "artifact_index": artifact_index,
    }
    results = {
        "schema": "omp.toyoshima.rollout_h6_results.v1",
        "status": "completed",
        "generated_utc": utc_now(),
        "protocol_sha256": protocol_sha,
        "source_bundle_sha256": source_sha,
        "tasks": task_summaries,
    }
    _write_json_create_only(run_dir / "run_manifest.json", manifest)
    _write_json_create_only(run_dir / "results.json", results)
    print(json.dumps({
        "status": "completed",
        "run_dir": run_dir.as_posix(),
        "es_18d_summaries": {k: v["es_18d"]["cycle_equal_summary"] for k, v in task_summaries.items()},
    }, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Toyoshima H6 frozen six-macro-step rollout diagnostic CLI.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="Metadata/hash/header/model-schema preflight without calcium decode.")
    p_ver = sub.add_parser("verify", help="Run deterministic analytic/moment controls without calcium decode.")
    p_ver.add_argument("--preflight", type=Path, required=True, help="Path to passed preflight JSON.")
    p_run = sub.add_parser("run", help="Run frozen-model H6 diagnostics across all 4 record-fold tasks.")
    p_run.add_argument("--preflight", type=Path, required=True, help="Path to passed preflight JSON.")
    p_run.add_argument("--verification", type=Path, required=True, help="Path to passed verification JSON.")
    p_run.add_argument("--execute", action="store_true", help="Explicit flag authorizing real calcium decode and rollout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "preflight":
        return cmd_preflight()
    if args.command == "verify":
        return cmd_verify(args.preflight)
    if args.command == "run":
        return cmd_run(args.preflight, args.verification, args.execute)
    raise ValueError(f"unsupported command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
