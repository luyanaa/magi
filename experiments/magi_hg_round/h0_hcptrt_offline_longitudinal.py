"""Survey exact hcptrt BIDS scan-date rows before any offline longitudinal scoring."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re

from . import h0_hcptrt_feasibility as prior
from .launch_contract import ROOT, pinned_json

PROTOCOL = {"path": "results/magi_hg/h0_hcptrt_offline_longitudinal_v1_protocol.json",
            "sha256": "eabafd458a0cd391dc5afa1ca33122f60342156569bed208057d13dfd4fb41b3",
            "commit": "ee63d5c09e3b433f3a7d03200aec6a1f52947c50"}
TIME_ONLY = re.compile(r"\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\Z")


def roster(inventory: dict, cfg: dict) -> dict[tuple[str, str], list[dict]]:
    groups = defaultdict(list)
    paths = set()
    allowed = set(cfg["public_subjects"])
    for run in inventory["runs"]:
        subject, session, task = run["subject"], run["session"], run["task"]
        p = PurePosixPath(run["path"])
        if (subject not in allowed or not re.fullmatch(r"ses-\d+", session) or not task.isalnum()
                or len(p.parts) != 4 or p.parts[:3] != (subject, session, "func")
                or not p.name.startswith(f"{subject}_{session}_task-{task}_") or not p.name.endswith("_bold.nii.gz")
                or p.as_posix() in paths):
            raise ValueError("Unexpected, duplicate, or nonpublic BOLD inventory path")
        groups[subject, session].append({k: run[k] for k in ("subject", "session", "task", "run", "path",
                                                              "listed_bold_sidecar", "listed_events")})
        paths.add(p.as_posix())
    if (len(groups) != cfg["expected_subject_sessions"] or len(paths) != cfg["expected_canonical_bold_runs"]
            or {key[0] for key in groups} != allowed):
        raise ValueError("Incomplete hcptrt public roster")
    return {key: sorted(value, key=lambda r: r["path"]) for key, value in sorted(groups.items())}


def scan_rows(raw: bytes, filenames: set[str]) -> dict[str, tuple[str, datetime | None]]:
    records = csv.reader(StringIO(raw.decode("utf-8-sig")), delimiter="\t", strict=True)
    columns = next(records, [])
    if len(set(columns)) != len(columns) or not {"filename", "acq_time"} <= set(columns):
        raise ValueError("Missing or ambiguous scans columns")
    key, time = columns.index("filename"), columns.index("acq_time")
    matches = {}
    for cells in records:
        if not cells:
            continue
        if len(cells) != len(columns):
            raise ValueError("Bad scans table width")
        name = cells[key]
        if name not in filenames:
            continue
        if name in matches:
            matches[name] = ("duplicate_exact_row", None)
            continue
        value = cells[time]
        if not prior.DATE.fullmatch(value):
            status = "time_only" if TIME_ONLY.fullmatch(value) else "missing_or_invalid_full_time"
            matches[name] = (status, None)
            continue
        try:
            matches[name] = ("exact_dated_row", datetime.fromisoformat(value))
        except ValueError:
            matches[name] = ("missing_or_invalid_full_time", None)
    return {p: matches.get(p, ("no_exact_row", None)) for p in sorted(filenames)}


def _read_session(source, limits, group, *, reader=prior.PublicReader):
    (subject, session), rows = group
    path = f"{subject}/{session}/{subject}_{session}_scans.tsv"
    client = reader(limits)
    client.bytes = client.gets = 0  # Not the original two-run feasibility continuation.
    times = {}
    try:
        data = client.metadata_file(source, path)
    except prior.HttpMiss as exc:
        status = "http_404" if exc.status == 404 else "non_404_transport_or_integrity"
    except (prior.INPUT_ERRORS + (ValueError,)):
        status = "non_404_transport_or_integrity"
    else:
        try:
            by_relpath = scan_rows(data, {r["path"].split("/", 2)[2] for r in rows})
        except (UnicodeError, ValueError, csv.Error):
            status = "invalid_scans_table"
        else:
            status = "scans_table_read"
            times = {r["path"]: by_relpath[r["path"].split("/", 2)[2]] for r in rows}
    session_result = {"subject": subject, "session": session, "scans_path": path, "status": status,
                      "canonical_bold_runs": len(rows), "gets": client.gets, "received_bytes": client.bytes,
                      "receipts": client.ledger}
    return session_result, [(r, *times.get(r["path"], (status, None))) for r in rows]


def redact_days(exact_rows: list[tuple[dict, str, datetime | None]]) -> list[dict]:
    time_axes = defaultdict(lambda: defaultdict(list))
    for r, status, stamp in exact_rows:
        if stamp is not None:
            time_axes[r["subject"]][stamp.utcoffset()].append((stamp, r["path"]))
    ordinal = {}
    for axes in time_axes.values():
        # IDs are local categorical labels, not exposed UTC offsets. Sort only within an axis.
        for axis_id, times in enumerate(axes.values(), start=1):
            current_day, day_number, within_day = None, 0, 0
            for stamp, path in sorted(times):
                if stamp.date() != current_day:
                    current_day, day_number, within_day = stamp.date(), day_number + 1, 0
                within_day += 1
                ordinal[path] = {"axis_id": axis_id, "day_ordinal": day_number, "within_day_order": within_day}
    return [{**r, "chronology_status": status, **ordinal.get(r["path"], {})} for r, status, _ in exact_rows]


def choose_cohort(runs: list[dict], history_k: list[int], target_days: int) -> tuple[list[dict], dict | None]:
    groups = defaultdict(list)
    for r in runs:
        if r["task"] != "rest":
            groups[r["subject"], r["task"]].append(r)
    support, candidates = [], []
    for (subject, task), rows in sorted(groups.items()):
        exact = [r for r in rows if r["run"] == 1 and r["listed_bold_sidecar"] and r["listed_events"]
                 and r["chronology_status"] == "exact_dated_row"]
        mixed = len({r["axis_id"] for r in exact}) > 1
        days, sessions = {}, set()
        if not mixed:
            for r in sorted(exact, key=lambda r: (r["day_ordinal"], r["within_day_order"], r["path"])):
                if r["session"] not in sessions and r["day_ordinal"] not in days:
                    days[r["day_ordinal"]] = r
                    sessions.add(r["session"])
        row = {"subject": subject, "task": task, "dated_run1_with_sidecars": len(exact),
               "mixed_axis": mixed, "distinct_date_sessions": len(days),
               "metadata_support_by_k": {str(k): len(days) >= k + target_days for k in history_k}}
        support.append(row)
        if row["metadata_support_by_k"][str(max(history_k))]:
            candidates.append((row, list(days.values())))
    if not candidates:
        return support, None
    first, days = min(candidates, key=lambda item: (-len(item[1]), item[0]["subject"], item[0]["task"]))
    selected = days[-(max(history_k) + target_days):]
    return support, {"subject": first["subject"], "task": first["task"],
                     "history": selected[:-target_days], "targets": selected[-target_days:],
                     "coverage_status": "requires_independently_locked_raw_100_parcel_audit"}


def execute(protocol: dict) -> dict:
    cfg = protocol["census"]
    pins = protocol["inputs"]
    source = pinned_json(pins["source"])["sources"]["raw"]
    pinned_json(pins["raw_operator"])
    groups = roster(pinned_json(pins["inventory"])["h0"], cfg)
    limits = cfg["transport_per_session"]
    started = datetime.now(timezone.utc).isoformat()
    sessions, timed = [], []
    with ThreadPoolExecutor(cfg["pool_workers"]) as workers:
        for session, rows in workers.map(lambda g: _read_session(source, limits, g), groups.items()):
            sessions.append(session)
            timed.extend(rows)
    runs = redact_days(timed)
    del timed
    options = protocol["offline_comparison"]
    support, nominated = choose_cohort(runs, options["history_days_k"], options["reserved_target_days"])
    return {"schema": "magi_hg.h0_hcptrt.offline_longitudinal.census.v1", "protocol": PROTOCOL,
            "reader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "started_at_utc": started,
            "source_revision": source["revision"], "subjects": cfg["public_subjects"],
            "sessions_attempted": len(sessions), "session_status": dict(Counter(r["status"] for r in sessions)),
            "canonical_runs_examined": len(runs), "run_status": dict(Counter(r["chronology_status"] for r in runs)),
            "subject_task_support": support, "nominated": nominated, "sessions": sessions, "runs": runs,
            "transport": {"gets": sum(r["gets"] for r in sessions), "received_bytes": sum(r["received_bytes"] for r in sessions),
                          "bold_objects": 0, "event_objects": 0}, "absolute_acquisition_times_archived": False,
            "offline_predictive_status": "pending_source_geometry" if nominated else "no_metadata_eligible_full_k_cohort",
            "online_status": "hold_no_measured_arrival_clock", "prediction_scores": None}


def main() -> None:
    cfg = pinned_json(PROTOCOL)
    dest = ROOT / cfg["artifacts"]["census"]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Refusing to overwrite the locked hcptrt census")
    result = execute(cfg)
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"[H0-Offline] {result['sessions_attempted']} sessions; {result['canonical_runs_examined']} canonical runs; "
          f"{result['session_status']}; {result['offline_predictive_status']}", flush=True)


if __name__ == "__main__":
    main()
