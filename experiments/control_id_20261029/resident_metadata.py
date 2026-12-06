"""Capture a declared resident subset; never request cloud hydration or full walks."""
from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

from experiment_io import ROOT

_TEXT_LIMIT = 128 * 1024
_HIGH_AVAILABILITY_FLAG = 0x40000000  # Raw observed bit; no platform name asserted.


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _capture_file(relative: str, logical_name: str, limit: int) -> dict[str, Any]:
    path = ROOT / relative
    record: dict[str, Any] = {"logical_name": logical_name, "path": relative,
                              "status": "unavailable", "text": None, "sha256": None}
    try:
        info = path.stat(follow_symlinks=False)
    except OSError as error:
        record.update(status="paused_missing_metadata", error_type=type(error).__name__,
                      errno=error.errno)
        return record
    blocks = getattr(info, "st_blocks", None)
    flags = getattr(info, "st_flags", 0)
    record.update(bytes=int(info.st_size), allocated_blocks=blocks, raw_flags=int(flags))
    if not stat.S_ISREG(info.st_mode):
        record["status"] = "paused_not_regular_file"
        return record
    if info.st_size > limit:
        record["status"] = "paused_text_size_limit"
        return record
    if flags & _HIGH_AVAILABILITY_FLAG or (
        info.st_size > 0 and (blocks is None or blocks == 0)
    ):
        record["status"] = "paused_payload_residency_unconfirmed"
        return record
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        record.update(status="paused_read_or_decode_error", error_type=type(error).__name__)
        return record
    record.update(status="read_resident_subset", text=text, sha256=_digest(raw))
    return record


def capture_resident_metadata(registration: dict) -> dict[str, Any]:
    settings = registration["settings"]
    sample = str(settings["resident_sample_id"])
    limit = int(settings["metadata_text_limit_bytes"])
    if sample != "112" or limit != _TEXT_LIMIT:
        raise ValueError("round2 permits only the declared sample112/128KiB whitelist")
    manifest = str(settings["real_manifest"])
    base = Path(manifest).parent.as_posix()
    declared = [
        (manifest, "manifest"),
        (f"{base}/opto_events/112.json", "generated_event_112"),
        (f"{base}/randi_labels/112.txt", "source_labels_112"),
        ("../exported_data/112_stim_neurons.txt", "raw_targets_112"),
        ("../exported_data/112_stim_volume_i.txt", "raw_onsets_112"),
    ]
    records = [_capture_file(path, name, limit) for path, name in declared]
    # Directory names only: no recursive walk, stat, payload read or hydration.
    try:
        names = sorted(os.listdir(ROOT.parent / "exported_data"))
        inventory_status = "top_level_names_only"
    except OSError as error:
        names = []
        inventory_status = f"paused_listing_{type(error).__name__}"
    candidate_terms = ("duration", "offset", "laser", "power", "dose", "calibrat")
    return {
        "sample_id": sample,
        "selection": "availability-selected descriptive subset, NOT a representative sample",
        "is_full_corpus_payload_audit": False,
        "complete_payload_audit_status": "paused_missing_locally_available_payloads",
        "text_limit_bytes": limit,
        "residency_policy": "skip nonempty zero-block/unknown-block or raw high-flag payloads; do not assign an unconfirmed flag name",
        "sources": records,
        "export_inventory_status": inventory_status,
        "top_level_export_entry_names": names,
        "filename_candidates_only": [name for name in names
                                      if any(term in name.lower() for term in candidate_terms)],
        "capture_implementation_sha256": _digest(Path(__file__).read_bytes()),
        "scope": "No network calls, full raw-data walk, trace payloads, forced downloads or assumed physical calibration.",
    }


def validate_snapshot(snapshot: dict[str, Any]) -> None:
    """Recheck captured evidence without touching the original data directories."""
    if snapshot["is_full_corpus_payload_audit"]:
        raise ValueError("resident subset cannot be reclassified as a full corpus audit")
    for record in snapshot["sources"]:
        if record["status"] == "read_resident_subset":
            if _digest(record["text"].encode("utf-8")) != record["sha256"]:
                raise ValueError(f"captured metadata hash mismatch: {record['logical_name']}")
        elif record["text"] is not None:
            raise ValueError("unread metadata cannot contain substituted text")


def captured_text(snapshot: dict[str, Any], logical_name: str) -> str | None:
    for record in snapshot["sources"]:
        if record["logical_name"] == logical_name:
            return record["text"]
    raise KeyError(logical_name)
