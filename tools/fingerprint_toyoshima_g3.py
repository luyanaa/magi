#!/usr/bin/env python3
"""Fingerprint the G3 source snapshot, environment, checkpoints, and reports."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "results" / "blocker_b" / "g3"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "g3_d" / "execution_fingerprint.json"

EXECUTION_SOURCES = (
    "core/stochastic_kda.py",
    "diagnostics/covariance_drift.py",
    "diagnostics/finite_sample_gaussian.py",
    "diagnostics/toyoshima_spectral_kda.py",
    "diagnostics/toyoshima_transfer.py",
    "tools/audit_toyoshima_transfer.py",
    "tools/train_toyoshima_spectral_kda.py",
    "tools/eval_toyoshima_spectral_kda.py",
)
RELATED_SOURCES = (
    "__init__.py",
    "core/__init__.py",
    "diagnostics/__init__.py",
    "tools/audit_toyoshima_subject_matrix.py",
    "tools/analytic_projection_oracle.py",
    "tools/audit_segment_drift.py",
    "tools/fingerprint_toyoshima_g3.py",
    "tools/smoke_toyoshima_g3_c5.py",
    "tests/test_covariance_drift.py",
    "tests/test_finite_sample_gaussian.py",
    "tests/test_toyoshima_stochastic_kda.py",
    "tests/test_toyoshima_transfer.py",
    "tests/test_stochastic_kda.py",
    "tests/test_stochastic_kda_convergence.py",
    "tests/test_audit_stochastic_kda_scale.py",
)
ENVIRONMENT_FILES = (
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "uv.lock",
    "poetry.lock",
    "environment.yml",
    "conda-lock.yml",
    "Pipfile",
    "Pipfile.lock",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: dict[str, Any]) -> str:
    body = dict(value)
    body.pop("protocol_sha256", None)
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git(*args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], check=False,
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None

def _git_bytes(*args: str) -> bytes | None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], check=False, capture_output=True,
    )
    return result.stdout if result.returncode == 0 else None


def _source_inventory(source_commit: str) -> list[dict[str, Any]]:
    roles: dict[str, set[str]] = {}
    for relative in EXECUTION_SOURCES:
        roles.setdefault(relative, set()).add("G3 execution")
    for relative in RELATED_SOURCES:
        roles.setdefault(relative, set()).add("G3-D provenance or validation")
    for pattern in (
        "tools/audit_toyoshima_g3*.py",
        "tools/audit_toyoshima_gaussian*.py",
        "tools/prepare_toyoshima_g3d*.py",
        "tests/test_toyoshima_g3d*.py",
    ):
        for path in ROOT.glob(pattern):
            roles.setdefault(path.relative_to(ROOT).as_posix(), set()).add("G3-D audit")

    inventory = []
    for relative in sorted(roles):
        path = ROOT / relative
        committed = _git_bytes("show", f"{source_commit}:{relative}")
        committed_sha = (
            hashlib.sha256(committed).hexdigest() if committed is not None else None)
        worktree_sha = _sha256(path) if path.is_file() else None
        inventory.append({
            "path": relative,
            "roles": sorted(roles[relative]),
            "tracked_at_source_commit": committed is not None,
            "committed_sha256": committed_sha,
            "committed_size_bytes": len(committed) if committed is not None else None,
            "working_tree_sha256": worktree_sha,
            "working_tree_size_bytes": (
                path.stat().st_size if path.is_file() else None),
            "working_tree_matches_commit": (
                committed_sha is not None and worktree_sha == committed_sha),
        })
    return inventory


def _hash_with_match(path: Path, pattern: re.Pattern[bytes]) -> tuple[str, bool]:
    digest = hashlib.sha256()
    overlap = b""
    matched = False
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            if not matched:
                data = overlap + block
                matched = pattern.search(data) is not None
                overlap = data[-128:]
    return digest.hexdigest(), matched


def _artifact_inventory(
    expected_protocol_sha: str,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, bool]]:
    inventory = []
    hashes = {}
    report_protocol_matches = {}
    pattern = re.compile(
        rb'^  "protocol_sha256"\s*:\s*"' +
        re.escape(expected_protocol_sha.encode("ascii")) + rb'"',
        re.MULTILINE)
    large_reports = {"per_subject_metrics.json", "scale_audit.json"}
    for path in sorted(RUN_DIR.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(RUN_DIR).as_posix()
        if relative in large_reports:
            digest, matches = _hash_with_match(path, pattern)
            report_protocol_matches[relative] = matches
        else:
            digest = _sha256(path)
        hashes[relative] = digest
        inventory.append({
            "path": relative,
            "sha256": digest,
            "size_bytes": path.stat().st_size,
        })
    return inventory, hashes, report_protocol_matches


def _validate_artifact_contract(
    file_hashes: dict[str, str],
    report_protocol_matches: dict[str, bool],
) -> dict[str, Any]:
    protocol_path = RUN_DIR / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = file_hashes["protocol.json"]
    canonical_sha = _canonical_sha256(protocol)
    if protocol.get("protocol_sha256") != canonical_sha:
        raise ValueError("protocol content does not match its canonical SHA-256")

    manifest_path = RUN_DIR / "models" / "manifest.json"
    manifest_key = "models/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("checkpoint manifest references a different protocol")
    verified_checkpoints = 0
    verified_metadata = 0
    for entry in manifest["models"]:
        for file_key, hash_key, counter in (
            ("checkpoint", "checkpoint_sha256", "checkpoint"),
            ("metadata", "metadata_sha256", "metadata"),
        ):
            relative = str(entry[file_key])
            if file_hashes.get(relative) != entry[hash_key]:
                raise ValueError(f"manifest hash mismatch for {relative}")
            if counter == "checkpoint":
                verified_checkpoints += 1
            else:
                verified_metadata += 1

    output_checks = {}
    for name in (
        "aggregate_report.json", "per_subject_metrics.json", "scale_audit.json",
        "c3_covariance_controls.json",
    ):
        if name not in file_hashes:
            continue
        if name in {"per_subject_metrics.json", "scale_audit.json"}:
            matches = report_protocol_matches.get(name, False)
        else:
            report = json.loads((RUN_DIR / name).read_text(encoding="utf-8"))
            matches = report.get("protocol_sha256") == protocol["protocol_sha256"]
        if not matches:
            raise ValueError(f"{name} references a different frozen protocol")
        output_checks[name] = {
            "protocol_sha256_matches": True,
            "file_sha256": file_hashes[name],
        }

    declared_checkpoints = int(manifest["checkpoint_count"])
    if declared_checkpoints != verified_checkpoints:
        raise ValueError(
            "manifest checkpoint count differs from verified checkpoint entries")
    if verified_metadata != verified_checkpoints:
        raise ValueError(
            "checkpoint metadata count differs from verified checkpoint count")
    provenance_sha = file_hashes["data_provenance.json"]
    if protocol["data"]["provenance_sha256"] != provenance_sha:
        raise ValueError("data-provenance hash differs from the frozen protocol")
    return {
        "protocol_file_sha256": protocol_sha,
        "protocol_internal_sha256": protocol["protocol_sha256"],
        "protocol_canonical_sha256_matches": True,
        "model_manifest_sha256": file_hashes[manifest_key],
        "manifest_protocol_sha256_matches": True,
        "checkpoint_count_declared": declared_checkpoints,
        "checkpoint_count_verified": verified_checkpoints,
        "checkpoint_metadata_count_verified": verified_metadata,
        "data_provenance_sha256": provenance_sha,
        "reports": output_checks,
    }





def _environment() -> dict[str, Any]:
    distributions = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            distributions[name.lower().replace("_", "-")] = distribution.version
    environment_files = [
        relative for relative in ENVIRONMENT_FILES
        if (ROOT / relative).is_file()
    ]
    try:
        fla_version = importlib.metadata.version("flash-linear-attention")
    except importlib.metadata.PackageNotFoundError:
        fla_version = None
    return {
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "runtime_versions": {
            name: distributions.get(name)
            for name in ("numpy", "scipy", "torch")
        },
        "fla_distribution_version": fla_version,
        "all_installed_distributions": dict(sorted(distributions.items())),
        "project_environment_spec_files": environment_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not RUN_DIR.is_dir():
        raise FileNotFoundError(RUN_DIR)
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to replace {output}; pass --overwrite")

    status = _git("status", "--short") or ""
    source_commit = _git("rev-parse", "HEAD")
    if source_commit is None:
        raise RuntimeError("unable to resolve the fingerprinted Git commit")
    protocol_hint = json.loads(
        (RUN_DIR / "protocol.json").read_text(encoding="utf-8"))
    artifact_files, artifact_hashes, report_protocol_matches = _artifact_inventory(
        str(protocol_hint["protocol_sha256"]))
    source_files = _source_inventory(source_commit)
    manifest = {
        "schema": "toyoshima_g3_execution_fingerprint_v1",
        "fingerprint_scope": (
            "committed source blobs at source_commit plus separately recorded "
            "worktree overlays, and every frozen G3 protocol, result, split, basis, "
            "checkpoint, and checkpoint-metadata file"
        ),
        "source_commit": source_commit,
        "source_branch": _git("branch", "--show-current"),
        "working_tree_clean": not bool(status),
        "working_tree_status_path_count": len(status.splitlines()),
        "source_worktree_divergence_count": sum(
            not item["working_tree_matches_commit"] for item in source_files),
        "historical_execution_identity": {
            "captured_during_original_run": False,
            "interpretation": (
                "This fingerprint identifies the source snapshot available now. "
                "The original protocol/checkpoints did not record a Git commit or "
                "execution-source hashes, so historical source identity is not "
                "retrospectively provable."
            ),
        },
        "contract_checks": _validate_artifact_contract(
            artifact_hashes, report_protocol_matches),
        "source_files": source_files,
        "artifact_files": artifact_files,
        "environment": _environment(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "fingerprinted",
        "source_commit": source_commit,
        "source_file_count": len(manifest["source_files"]),
        "source_worktree_divergence_count": manifest[
            "source_worktree_divergence_count"],
        "artifact_file_count": len(manifest["artifact_files"]),
        "checkpoint_count_verified": manifest["contract_checks"][
            "checkpoint_count_verified"],
        "output": str(output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
