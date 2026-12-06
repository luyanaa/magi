"""Record, in one place, that the configured signal/label files cannot be read
and that no byte-identical copy exists in any readable frozen archive.

Writes receipts/data_unavailability.json. Nothing is recomputed from an older
materialisation; candidates are listed with the reason they were rejected.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
PLAN = REPO_ROOT / "experiments" / "toyoshima_state_sufficiency" / "source_plan.json"
OUT = EXP_DIR / "receipts" / "data_unavailability.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    manifest_path = EXP_DIR / "receipts" / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    read_attempts = []
    for rec in manifest.get("records", []):
        read_attempts.append(
            {
                "sample_id": rec["sample_id"],
                "signal_read_ok": rec["signal"].get("read_ok"),
                "signal_error": rec["signal"].get("read_error"),
                "label_read_ok": rec["labels"].get("read_ok"),
                "label_error": rec["labels"].get("read_error"),
            }
        )

    doc = {
        "schema": "toyoshima_signal_plausibility_history_data_availability_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verdict": "CONFIGURED_SIGNAL_AND_LABEL_FILES_UNREADABLE_NO_EXACT_COPY_FOUND",
        "configured_root": {
            "resolved_path": manifest.get("data_root_resolved"),
            "plan_path_template": plan["source_contract"]["signal_path_template"],
            "metadata_reachable": "stat/ls and directory listing work; file_size and mtime are served from the Drive metadata db",
            "content_readable": False,
            "observed_error": "TimeoutError: [Errno 60] Operation timed out, on every byte read (open+read, np.load mmap and non-mmap, cp)",
            "works_for": "files already in the local Google Drive content cache (the brain_moe_pinn repo itself, cleandata_smoothened2/*.csv)",
        },
        "files_pinned": {
            "signals": len(plan["records"]),
            "labels": len(plan["records"]),
            "signal_sha256_pins": [r["signal"]["sha256"] for r in plan["records"]],
            "label_sha256_pins": [r["labels"]["sha256"] for r in plan["records"]],
        },
        "read_attempts": read_attempts,
        "read_attempt_summary": {
            "signals_failed": sum(1 for r in read_attempts if not r["signal_read_ok"]),
            "labels_failed": sum(1 for r in read_attempts if not r["label_read_ok"]),
            "records": len(read_attempts),
        },
        "exact_copy_search": {
            "rule": "a candidate is only eligible if the recovered payload reproduces the source-plan sha256 pin for that record; same label set, same shapes, or an equivalent preprocessing recipe are not sufficient",
            "repository_wide_checks": [
                {
                    "check": "any file in the repo whose size equals array_nbytes+128 of one of the 20 pinned arrays",
                    "scope": "repo tree excluding .venv/.git and this study",
                    "result": "0 hits",
                },
                {
                    "check": "any *.npy outside .venv",
                    "scope": "repo tree",
                    "result": "0 hits (only numpy/matplotlib/scipy test fixtures inside .venv)",
                },
            ],
            "archive_candidates": [
                {
                    "path": "experiments/toyoshima_gain_kernel_20261030/smoke_final_evidence.tar",
                    "members": 15,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: no signal payload",
                },
                {
                    "path": "experiments/toyoshima_gain_kernel_20261030/inputs.tar",
                    "members": 65,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: contains the 24-record old npz materialisation only",
                },
                {
                    "path": "experiments/toyoshima_gain_kernel_20261030/inputs_v2.tar",
                    "members": 66,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: same, plus pinned documents",
                },
                {
                    "path": "experiments/toyoshima_gain_kernel_20261030/evidence_v2.tar",
                    "members": 138,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: run evidence, no signal payload",
                },
                {
                    "path": "experiments/toyoshima_gain_kernel_20261030/portable_replay/inputs_v2.tar",
                    "members": 66,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: duplicate of inputs_v2.tar",
                },
                {
                    "path": "experiments/toyoshima_gain_kernel_20261030/portable_replay/evidence_v2.tar",
                    "members": 138,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: duplicate of evidence_v2.tar",
                },
                {
                    "path": "experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz",
                    "members": 43,
                    "npy_or_calcium_members": 0,
                    "verdict": "rejected: JSON summaries and per-record rollups only",
                },
                {
                    "path": "experiments/toyoshima_control_20261029/frozen_evidence_bundle_manifest.json",
                    "members_listed": 272,
                    "bundle_present": False,
                    "verdict": "rejected: bundle frozen_evidence.tar (1.63 GB) is not in the readable tree; listed members are the old npz materialisation and code, no *.npy/*.txt payload",
                },
            ],
            "different_materialisation_candidates": [
                {
                    "path": "experiments/toyoshima_control_20261029/dataset/record_{1..24}.npz",
                    "arrays": "calcium (6000, C) float64, valid (6000, C) bool, names (C,), source_column_indices (C,)",
                    "observed_C": {"record_1": 78, "record_2": 114, "record_10": 148, "record_19": 147},
                    "configured_C": {
                        r["sample_id"]: r["signal"]["shape"][0] for r in plan["records"]
                    },
                    "verdict": "rejected: transposed float64 array with a different channel universe (C differs from every configured record) and a different row order; cannot be byte-identical and cannot be row-verified against the pins",
                },
                {
                    "path": "../data_ladder/c_elegans_salt/../../cleandata_smoothened2/{sample_id}_ratio.csv + _uniqNames.csv",
                    "status": "readable",
                    "verdict": "rejected: upstream ratio CSVs with a 78-name universe; the configured arrays are a reordered, filtered, float32 subset with per-trace scaling. No materialisation implementation exists in this repo, so a rebuild could not be shown to reproduce the pinned sha256 and is not attempted",
                },
            ],
            "conclusion": "No readable location in this repository or its cached Drive layer holds a byte-identical copy of the 20 pinned .npy arrays or 20 pinned .txt label files.",
        },
        "what_would_unblock": {
            "primary": "restore readable access to ../data_ladder/c_elegans_salt (Drive client reconnect); then scripts/preflight_read.py re-verifies all 40 sha256 pins before any figure is drawn",
            "rejected": "silently substituting an older materialisation, a rebuilt array, or a different source",
        },
        "environment_state": {
            "drive_app_version": "133.0 (/Applications/Google Drive.app)",
            "drivefs_core": "not running; last log event 2026-11-01T03:10:43Z 'Core terminated with NO_FAILURE ... SUCCESSFUL_EXIT' followed by 'Core is stopped'",
            "file_provider_extension": "com.google.drivefs.fpext 133.0 registered, no process",
            "mount": "~/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com (metadata served, payload hydration unavailable)",
            "network": "en0 reachable (172.20.10.2), utun4 VPN present",
            "content_cache": "74 chunk files, 70 ranges in chunks.db, none for item id 1xtFBR_nO5gNt8JbtZWUnFZ7NmTJOvj-1 (= calcium/1.npy)",
            "action_taken": "none: no GUI launch, no sign-in, no DriveFS database or cache modification",
        },
        "inputs_verified": {
            "plan_sha256": sha256_file(PLAN),
            "plan_sha256_pin": manifest.get("plan", {}).get("expected_sha256"),
            "plan_matches": sha256_file(PLAN) == manifest.get("plan", {}).get("expected_sha256"),
            "input_manifest": {"path": "receipts/input_manifest.json", "sha256": sha256_file(manifest_path)},
        },
    }
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": doc["verdict"], "signals_failed": doc["read_attempt_summary"]["signals_failed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
