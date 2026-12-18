"""Check older public axes without splicing dates or reading any imaging object."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from . import h0_hcptrt_offline_longitudinal as offline
from .launch_contract import ROOT, pinned_json
from .longitudinal_inventory import Catalog, tree

PROTOCOL = {"path": "results/magi_hg/h0_hcptrt_offline_historic_v1_protocol.json",
            "sha256": "a8eac3a6a8601b1b6e9befb1ea1b4712c7450b415e4aa566a7cf74d74d73df5e",
            "commit": "0983d69769ad95e3a8d004ffda22408cfc33a2d7"}


def blobs(registry):
    return {row["path"]: (row["sha"], row["mode"]) for row in registry["tree"] if row["type"] == "blob"}


def screen(primary, archived, old):
    status_by_path = {r["scans_path"]: r["status"] for r in archived["sessions"]}
    known_missing = {primary[p] for p, status in status_by_path.items() if status == "http_404" and p in primary}
    runs_by_session = defaultdict(list)
    for row in archived["runs"]:
        runs_by_session[row["subject"], row["session"]].append(row)
    report, joined, possible = [], {}, defaultdict(set)
    for key, runs in sorted(runs_by_session.items()):
        subject, session = key
        scans = f"{subject}/{session}/{subject}_{session}_scans.tsv"
        blob = old.get(scans)
        if blob is None:
            status = "no_scans_blob"
        elif blob in known_missing:
            status = "same_blob_as_primary_404_not_retried"
        else:
            status = "bound_scans_pointer_unprobed"
        matching = []
        for r in runs:
            p = r["path"]
            if p in primary and old.get(p) == primary[p]:
                prefix = p.removesuffix("_bold.nii.gz")
                matching.append({**{k: r[k] for k in ("subject", "session", "task", "run", "path")},
                                 "raw_git_blob": primary[p][0], "listed_bold_sidecar": prefix+"_bold.json" in old,
                                 "listed_events": prefix+"_events.tsv" in old})
        ready = [r for r in matching if r["run"] == 1 and r["task"] != "restingstate"
                 and r["listed_bold_sidecar"] and r["listed_events"]]
        if ready and status == "bound_scans_pointer_unprobed":
            joined[key] = matching
            for r in ready:
                possible[subject, r["task"]].add(session)
        report.append({"subject": subject, "session": session, "scans_path": scans,
                       "scans_git_blob": None if blob is None else blob[0], "status": status,
                       "identical_raw_bold_blobs": len(matching), "bound_run1_with_sidecars": len(ready)})
    return report, joined, possible


def audit_axis(source, primary, archived, old, cfg, opts):
    rows, groups, potential = screen(primary, archived, old)
    required = max(opts["history_days_k"]) + opts["reserved_target_days"]
    allowed = {(s, session) for (s, _), sessions in potential.items() if len(sessions) >= required
               for session in sessions}
    receipts, dated = [], []
    if allowed:
        targets = [(key, groups[key]) for key in sorted(allowed)]
        with ThreadPoolExecutor(cfg["pool_workers"]) as workers:
            for session, times in workers.map(lambda g: offline._read_session(source, cfg["transport_per_session"], g), targets):
                receipts.append(session)
                dated.extend(times)
    runs = offline.redact_days(dated)
    support, cohort = offline.choose_cohort(runs, opts["history_days_k"], opts["reserved_target_days"])
    return {"revision": source["revision"], "session_path_status": dict(Counter(row["status"] for row in rows)),
            "max_potential_sessions_for_one_subject_task": max(map(len, potential.values()), default=0),
            "potential_distinct_sessions": [{"subject": s, "task": task, "sessions": sorted(x)}
                                            for (s, task), x in sorted(potential.items())],
            "canonical_bold_git_blob_matches": sum(r["identical_raw_bold_blobs"] for r in rows),
            "required_distinct_days": required, "sessions": rows, "date_tables_attempted": receipts,
            "dated_run_evidence": runs, "date_support": support, "nominated": cohort,
            "status": ("requires_separate_raw_audit" if cohort else "no_metadata_eligible_full_k_cohort")}


def execute(lock):
    cfg = pinned_json(lock["inputs"]["offline"])
    archived = pinned_json(lock["inputs"]["primary_census"])
    source = pinned_json(cfg["inputs"]["source"])["sources"]["raw"]
    inventory = pinned_json(cfg["inputs"]["inventory"])["h0"]
    client = Catalog(lock["tree_transport"])
    base = tree(client, source["repo"], source["revision"])
    if base["sha"] != inventory["source_tree_ids"]["raw"]:
        raise ValueError("Primary Git tree does not match its frozen release")
    primary = blobs(base)
    reports = {}
    for axis in lock["historic_revisions"]:
        historic = {**source, "revision": axis["revision"]}
        try:
            old = tree(client, historic["repo"], historic["revision"])
        except (OSError, ValueError) as exc:
            reports[axis["release"]] = {"status": "catalog_unavailable", "error_type": type(exc).__name__}
        else:
            reports[axis["release"]] = {"tree_id": old["sha"], **audit_axis(historic, primary, archived, blobs(old),
                                                             cfg["census"], cfg["offline_comparison"])}
    return {"schema": "magi_hg.h0_hcptrt.offline_historic.results.v1", "protocol": PROTOCOL,
            "reader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "primary_tree": base["sha"],
            "tree_metadata_receipts": client.ledger, "tree_requests": client.requests, "histories": reports,
            "absolute_acquisition_times_archived": False, "bold_objects": 0, "event_objects": 0, "prediction_scores": None}


def main():
    lock = pinned_json(PROTOCOL)
    dest = ROOT / lock["artifact"]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Refusing to overwrite the hcptrt historical audit")
    report = execute(lock)
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for release, row in report["histories"].items():
        print(f"[H0-Offline] {release} {row['status']}; possible sessions at most "
              f"{row.get('max_potential_sessions_for_one_subject_task', 'unknown')}", flush=True)


if __name__ == "__main__":
    main()
