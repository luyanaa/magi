"""Screen only the frozen wholly-unused IBL pool, then score exactly its sealed split."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryFile

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay, m2_ibl_v3_screen as admission
from . import m3_ibl_short_replication as inherited
from . import m4_ibl_multiscale_assay as assay

PROTOCOL = {"path": "results/magi_hg/m4_ibl_multiscale_v1_protocol.json",
            "sha256": "9d6e3d952d317650876135d4ad680d0b2ee231afefde883037bf006d8040e122",
            "commit": "52386419255f12f77f93e4e18bc6f48d2124bfb2"}
SPLIT = "magi_hg.m4_ibl.multiscale.split.v1"
RESULT = "magi_hg.m4_ibl.multiscale.result.v1"
META = inherited.META


def require(test, reason):
    if not test:
        raise src.IntakeError(reason)


def _contains(value, needle):
    if isinstance(value, str):
        return value == needle
    if isinstance(value, dict):
        return any(_contains(v, needle) for v in value.values())
    if isinstance(value, list):
        return any(_contains(v, needle) for v in value)
    return False


def materials(cfg):
    sources = cfg["sources"]
    for path, digest in sources["code_sha256"].items():
        require(temporal._sha(contract.ROOT / path) == digest, "An inherited implementation pin changed")
    base = contract.pinned_json(sources["base"])
    contract.pinned_json(sources["development_protocol"])
    docs = {pin["path"]: contract.pinned_json(pin) for pin in sources["prior_artifacts"]}
    rows = cfg["excluded_identities"]
    require(len(rows) == len({row["subject"] for row in rows}) == 18
            and {row["subject"] for row in rows} == set(cfg["enrollment"]["excluded_previous_subjects"]),
            "The frozen prior-subject exclusion table changed")
    identities = {"subject": set(), "eid": set(), "pid": set()}
    for row in rows:
        for field in identities:
            require(isinstance(row.get(field), str) and row[field] and row[field] not in identities[field],
                    "A prior identity is missing or duplicated")
            identities[field].add(row[field])
        require(row["sources"] and all(path in docs for path in row["sources"]),
                "A prior identity has no pinned provenance")
        for path in row["sources"]:
            require(_contains(docs[path], row["subject"]) and _contains(docs[path], row["eid"])
                    and _contains(docs[path], row["pid"]),
                    "A prior identity is not grounded in its pinned artifact")
    require(all(all(candidate[field] not in identities[field] for field in identities)
                for candidate in cfg["candidates_in_order"]),
            "A previously used subject, insertion, or session was nominated")
    return base, {key: sorted(values) for key, values in identities.items()}


def ranked_pool(cfg, base, registry_cache):
    require(registry_cache.is_dir(), "The locked offline IBL registry cache is missing")
    client = src.PublicSources(registry_cache, base["sources"]["bucket"],
                               {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 10})
    enroll = cfg["enrollment"]
    budget = {**base["budget"], "candidate_mouse_limit": enroll["registry_distinct_mouse_rank_limit"]}
    entries, description = m0._registry(client, {**base, "budget": budget})
    eligible = [(dict(row, rank=i), units) for i, (row, units) in enumerate(entries, 1)
                if row["subject"] not in enroll["excluded_previous_subjects"]
                and min(map(len, units.values())) >= enroll["units_per_region"]]
    require(len(eligible) == enroll["expected_gross_unused_mice"] and client.request_count == 0
            and client.bytes_received == 0 and all(r["cached"] for r in client.ledger)
            and client.ledger[-1]["sha256"] == cfg["sources"]["aggregate_cluster_sha256"],
            "Offline registry snapshot or gross unused count changed")
    pool = eligible[:len(cfg["candidates_in_order"])]
    records = [{**{k: row[k] for k in inherited.ID_FIELDS},
                "gross_units": [len(units[r]) for r in enroll["regions"]]} for row, units in pool]
    require(records == cfg["candidates_in_order"], "Public metadata does not reproduce the frozen candidate order")
    return pool, {"inventory": description, "gross_unused_candidates": len(eligible), "GETs": 0,
                  "objects": client.ledger}


def selected_gate(data, cfg):
    return inherited.selected_gate(data, cfg)


def metadata_receipts(data):
    return inherited.metadata_receipts(data)


def range_plan(row, cfg, bucket, screen_receipts):
    return inherited.range_plan(row, cfg, bucket, screen_receipts)


def runner_pins():
    return {str(p.relative_to(contract.ROOT)): temporal._sha(p) for p in
            (Path(__file__).resolve(), Path(assay.__file__).resolve(),
             Path(inherited.__file__).resolve())}


def screen(cfg, base, cache, registry_cache, exposure):
    pool, registry = ranked_pool(cfg, base, registry_cache)
    limits = cfg["transport"]
    client = inherited.IBLClient(cache, base, limits, limits["screen_max_http_gets"],
                                 limits["screen_max_total_bytes"],
                                 prefixes=tuple(m0._prefix(row) for row, _ in pool))
    rows = admission.screen(cfg, base, pool, client)
    out = {"schema": SPLIT, "protocol": PROTOCOL, "runner_sha256": runner_pins(),
           "excluded_identities": exposure, "registry": registry, "screened": rows,
           "transport": {"GETs": client.request_count, "bytes": client.bytes_received,
                         "objects": client.ledger, "opens": client.opens},
           "event_rows_opened": 0}
    selected, complete = selected_gate(out, cfg)
    out.update(admission_complete=complete, subjects=[r["subject"] for r in selected])
    metadata = metadata_receipts(out)
    for row in selected:
        range_plan(row, cfg, client.bucket, metadata)
    return out


def score_mouse(row, cfg, base, cache, plan):
    limits, enroll = cfg["transport"], cfg["enrollment"]
    target, meta = row["selected"], row["footer"]
    old, allowed = plan
    client = inherited.IBLClient(cache, base, limits, len(allowed) + 4, target["projected_bytes"],
                                 allowed=allowed)
    offline = src.PublicSources(cache, client.bucket,
                                {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1})
    result = {"subject": row["subject"], "eid": row["eid"], "pid": row["pid"], "lab": row["lab"],
              "windows_s_half_open": target["windows_s_half_open"], "engineering_pass": False}
    from pyarrow import ArrowInvalid
    try:
        files = replay._sidecar_files(row, offline)
        bpod = replay._clock_recheck(row, cfg, base, files)
        fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
        knots = np.load(files["sync"], allow_pickle=False)
        asset = src.Asset(**row["asset"])
        gate = base["clock_gate"]
        followup = {"row_groups_per_window": target["row_groups_per_window"],
                    "sorted_projected_bytes": target["projected_bytes"],
                    "max_sorted_projected_bytes": limits["max_projected_bytes_per_target"]}
        policy = {"max_sorted_range_bytes": limits["max_sort_logical_object_bytes"],
                  "max_footer_bytes": limits["max_footer_bytes"]}
        with TemporaryFile(dir=cache) as spool:
            view = ranges.SpikeProjection(client, asset, spool, policy, meta["sha256"], meta["upper_bytes"])
            require([r["purpose"] for r in client.ledger] == list(META)
                    and all(r == old[r["purpose"]] for r in client.ledger),
                    "Versioned Parquet metadata changed from screening")
            groups = temporal._plan_groups(view, result["windows_s_half_open"], followup)
            expected = replay._check_ranges(view, meta, groups, target, limits, asset)
            replay._fetch_ranges(view, client, expected, asset)
            require(client.bytes_received == target["projected_bytes"] and len(client.ledger) == len(allowed),
                    "Signal transport did not reconcile with exact projected bytes")
            loaded = replay._load_events(view, groups)
        phases = []
        for window, group in zip(result["windows_s_half_open"], groups, strict=True):
            t, _, c, ap = replay._clip_phase(loaded, group, window, gate, fs, knots, row["ap_anchor_span_s"])
            phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
        panel, support = replay.fit_panel(phases[0]["clusters"], row["qualified_units"], enroll["regions"],
                                          enroll["units_per_region"], enroll["fit_min_spikes_per_unit"])
        result.update(panel=panel, fit_support=support, ap=[p["ap"] for p in phases], bpod=bpod)
        result["assay"] = assay.evaluate(phases, panel, cfg["assay"])
        result["engineering_pass"] = True
    except (src.IntakeError, OSError, ArrowInvalid, np.linalg.LinAlgError) as exc:
        result["issue"] = str(exc)
    result["transport"] = {"GETs": client.request_count, "bytes": client.bytes_received,
                           "offline_GETs": offline.request_count, "ranges": client.ledger,
                           "opens": client.opens}
    return result


def _unscored(cfg, sealed, split_pin, exposure, complete, selected, metadata, old_transport):
    return {
        "schema": RESULT, "protocol": PROTOCOL, "split": split_pin, "runner_sha256": runner_pins(),
        "versions": {p: version(p) for p in ("numpy", "pyarrow")},
        "exposures": exposure, "status": "unscored", "scored": False,
        "admission_complete": complete, "animals": [],
        "blocking": {
            "reason": "The sealed split did not admit six wholly unused mice under the frozen protocol; no signal scoring and no animal substitution.",
            "screened": [{"rank": r["rank"], "subject": r["subject"], "disposition": r["disposition"]}
                         for r in sealed["screened"]],
            "eligible_subjects": [r["subject"] for r in selected],
            "transport": old_transport, "registry": sealed["registry"],
            "event_rows_opened": sealed["event_rows_opened"],
            "metadata_receipts": len(metadata),
        },
        "acceptance": {"engineering_complete": False, "decision": "incomplete_no_replication_claim",
                       "one_second": {"status": "not_scored",
                                      "reason": cfg["assay"]["gate"]["one_second"]},
                       "automatic_promotion": "none"},
        "automatic_promotion": "none",
    }


def score(cfg, base, cache, sealed, split_pin, exposure):
    require(sealed["schema"] == SPLIT and sealed["protocol"] == PROTOCOL
            and sealed["runner_sha256"] == runner_pins() and sealed["event_rows_opened"] == 0
            and sealed["excluded_identities"] == exposure,
            "Only the committed pre-signal split from this exact runner is admissible")
    selected, complete = selected_gate(sealed, cfg)
    require(sealed["subjects"] == [r["subject"] for r in selected]
            and sealed["admission_complete"] == complete,
            "Sealed cohort status does not reconcile")
    old_transport, limits = sealed["transport"], cfg["transport"]
    require(old_transport["GETs"] == len(old_transport["opens"]) <= limits["screen_max_http_gets"]
            and old_transport["bytes"] <= limits["screen_max_total_bytes"]
            and sealed["registry"]["GETs"] == 0,
            "Metadata split exceeded its locked transport bounds")
    metadata = metadata_receipts(sealed)
    if not complete or len(selected) != cfg["decision"]["required_targets"]:
        return _unscored(cfg, sealed, split_pin, exposure, complete, selected, metadata, old_transport)
    plans = [range_plan(r, cfg, base["sources"]["bucket"], metadata) for r in selected]
    require(sum(len(p[1]) + 4 for p in plans) <= limits["run_max_http_gets"]
            and sum(r["selected"]["projected_bytes"] for r in selected) <= limits["run_max_total_bytes"],
            "Signal budget is overcommitted")
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(score_mouse, row, cfg, base, cache, plan)
                 for row, plan in zip(selected, plans, strict=True)]
        rows = []
        for task in tasks:
            row = task.result()
            rows.append(row)
            print(f'[M4 multiscale] {row["subject"]}: '
                  f'{"PASS" if row["engineering_pass"] else row["issue"]}', flush=True)
    totals = {key: sum(r["transport"][key] for r in rows) for key in ("GETs", "bytes", "offline_GETs")}
    require(totals["GETs"] <= limits["run_max_http_gets"] and totals["bytes"] <= limits["run_max_total_bytes"]
            and totals["offline_GETs"] == 0, "Signal run exceeded its locked transport bounds")
    return {"schema": RESULT, "protocol": PROTOCOL, "split": split_pin, "runner_sha256": runner_pins(),
            "versions": {p: version(p) for p in ("numpy", "pyarrow")},
            "exposures": exposure, "status": "scored", "scored": True,
            "admission_complete": complete, "animals": rows, "transport": totals,
            "acceptance": assay.verdict(rows, cfg, complete), "automatic_promotion": "none"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("screen", "score"))
    cache = Path.home() / "Library/Caches/magi-hg"
    parser.add_argument("--cache", type=Path, default=cache / "ibl-m4-multiscale-v1")
    parser.add_argument("--registry-cache", type=Path, default=cache / "ibl-m0-v1")
    parser.add_argument("--split-sha256")
    parser.add_argument("--split-commit")
    args = parser.parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    path = contract.ROOT / cfg["artifacts"]["split" if args.action == "screen" else "result"]
    require(not path.exists() and not path.is_symlink(), "A frozen M4 artifact cannot be overwritten")
    require(args.cache.resolve() == (cache / "ibl-m4-multiscale-v1").resolve()
            and not args.cache.is_symlink() and args.cache.resolve() != args.registry_cache.resolve(),
            "Use only the private M4 cache")
    base, exposure = materials(cfg)
    started = datetime.now(timezone.utc).isoformat()
    if args.action == "screen":
        args.cache.mkdir(mode=0o700, exist_ok=True)
        out = screen(cfg, base, args.cache, args.registry_cache, exposure)
        status = {"admitted": out["subjects"], "complete": out["admission_complete"],
                  "screened": len(out["screened"])}
    else:
        require(args.split_sha256 and args.split_commit and re.fullmatch(r"[0-9a-f]{64}", args.split_sha256)
                and re.fullmatch(r"[0-9a-f]{40}", args.split_commit),
                "Pass the separately committed split identity before reading events")
        pin = {"path": cfg["artifacts"]["split"], "sha256": args.split_sha256, "commit": args.split_commit}
        out = score(cfg, base, args.cache, contract.pinned_json(pin), pin, exposure)
        status = {"scored": out["scored"], "decision": out["acceptance"]["decision"]}
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({**out, "started_at_utc": started}, indent=2, allow_nan=False) + "\n")
    print(f"[M4 multiscale] {path.relative_to(contract.ROOT)}: {json.dumps(status)}", flush=True)


if __name__ == "__main__":
    main()
