"""Screen only the locked unused IBL pool, then score exactly its sealed split."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
import http.client
import json
from pathlib import Path
import re
import ssl
from tempfile import TemporaryFile
from urllib.error import URLError
from urllib.parse import parse_qs, quote, unquote, urlsplit

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay, m2_ibl_v3_screen as admission
from . import m3_ibl_short_assay as assay

PROTOCOL = {"path": "results/magi_hg/m3_ibl_short_replication_v1_protocol.json",
            "sha256": "2a4595a9853b891746a3ba087b032c3a15e6f63c5bd64469266b0f1e220f10a6",
            "commit": "050b506253b0a8dc57e6bf0d71a5e80d4d361347"}
SPLIT = "magi_hg.m3_ibl.short_replication.split.v1"
ID_FIELDS = ("rank", "subject", "eid", "pid", "lab", "probe_name")
META = ("header", "trailer", "footer")


def require(test, reason):
    if not test:
        raise src.IntakeError(reason)


class IBLClient(src.PublicSources):
    """Direct anonymous S3 only; preserve original IBL budgets and log openings."""
    def __init__(self, root, base, limits, calls, size, *, prefixes=(), allowed=None):
        super().__init__(root, base["sources"]["bucket"], {**base["budget"], "max_http_gets": calls,
                         "max_total_bytes": size, "http_timeout_s": limits["socket_timeout_s"]})
        self.prefixes, self.allowed = prefixes, allowed
        self.opens = []

    @contextmanager
    def _open(self, request):
        link = request if isinstance(request, str) else request.full_url
        location = urlsplit(link)
        require(location.scheme == "https" and location.netloc == urlsplit(self.bucket).netloc
                and not location.fragment, "Non-official IBL endpoint")
        headers = {} if isinstance(request, str) else {name.lower(): v for name, v in request.header_items()}
        byte_range = headers.get("range")
        if self.allowed is not None:
            key = (link, byte_range)
            require(not location.query and key in self.allowed and self.allowed[key] == headers.get("if-match"),
                    "Requested bytes are outside the committed signal split")
        elif location.query:
            q = parse_qs(location.query)
            require(location.path == "/" and q.get("prefix", [None])[0] in self.prefixes and not byte_range,
                    "An unregistered session key listing was requested")
        else:
            path = unquote(location.path).lstrip("/")
            require(path.startswith(self.prefixes) and (not any(token in path for token in (".ap.bin", ".lf.bin", ".cbin")))
                    and (byte_range is not None) == ("passingSpikes.table" in path),
                    "Screening attempted a whole sorted, electrode, or unregistered session download")
        for attempt in (1, 2):
            require(self.request_count < self.budget["max_http_gets"], "Locked public HTTP budget exhausted")
            conn = http.client.HTTPSConnection(location.hostname, timeout=self.budget["http_timeout_s"])
            self.request_count += 1
            receipt = {"url": link, "range": byte_range, "attempt": attempt, "status": None}
            self.opens.append(receipt)
            try:
                conn.request("GET", location.path + ("?" + location.query if location.query else ""), headers=headers)
                response = conn.getresponse()
            except (ssl.SSLEOFError, ConnectionResetError, TimeoutError) as exc:
                conn.close()
                receipt["open_error"] = type(exc).__name__
                if attempt == 1:
                    continue
                raise URLError(type(exc).__name__) from exc
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                receipt["open_error"] = type(exc).__name__
                raise URLError(type(exc).__name__) from exc
            try:
                with response:
                    receipt["status"] = response.status
                    if response.status != (206 if byte_range else 200):
                        raise URLError(f"official S3 HTTP {response.status}")
                    response.geturl = lambda: link  # This direct connection never follows redirects.
                    yield response
                return
            finally:
                conn.close()

    def _read(self, stream, max_size):
        try:
            yield from super()._read(stream, max_size)
        except http.client.IncompleteRead as exc:
            self.bytes_received += len(exc.partial)
            raise URLError("incomplete S3 response") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise URLError("interrupted S3 response body") from exc


def materials(cfg):
    sources = cfg["sources"]
    for p, digest in sources["code_sha256"].items():
        require(temporal._sha(contract.ROOT / p) == digest, "An inherited implementation pin changed")
    base = contract.pinned_json(sources["base"])
    contract.pinned_json(sources["development_protocol"])
    identities = {"subject": set(), "eid": set(), "pid": set()}
    for pin in sources["exposure_ledgers"]:
        ledger = contract.pinned_json(pin)
        rows = ledger[pin["identity_list"]] if "identity_list" in pin else [ledger[pin["identity_object"]]]
        for row in rows:
            for field in identities:
                value = row.get(field) or row.get("identity", {}).get(field)
                if value:
                    identities[field].add(value)
    require(identities["subject"] == set(cfg["enrollment"]["excluded_previous_subjects"]), "Prior whole-mouse exposures differ")
    require(all(all(row[key] not in old for key, old in identities.items()) for row in cfg["candidates_in_order"]),
            "A previously used subject, insertion, or session was nominated")
    return base, {k: sorted(v) for k, v in identities.items()}


def ranked_pool(cfg, base, registry_cache):
    require(registry_cache.is_dir(), "The locked offline IBL registry cache is missing")
    client = src.PublicSources(registry_cache, base["sources"]["bucket"], {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 10})
    enroll = cfg["enrollment"]
    budget = {**base["budget"], "candidate_mouse_limit": enroll["registry_distinct_mouse_rank_limit"]}
    entries, description = m0._registry(client, {**base, "budget": budget})
    eligible = [(dict(row, rank=i), units) for i, (row, units) in enumerate(entries, 1)
                if row["subject"] not in enroll["excluded_previous_subjects"] and min(map(len, units.values())) >= 20]
    require(len(eligible) == enroll["expected_gross_unused_mice"] and client.request_count == 0 and client.bytes_received == 0
            and all(r["cached"] for r in client.ledger) and client.ledger[-1]["sha256"] == cfg["sources"]["aggregate_cluster_sha256"],
            "Offline registry snapshot or gross candidate count changed")
    pool = eligible[:len(cfg["candidates_in_order"])]
    records = [{**{k: row[k] for k in ID_FIELDS}, "gross_units": [len(units[r]) for r in enroll["regions"]]} for row, units in pool]
    require(records == cfg["candidates_in_order"], "Public metadata does not reproduce the frozen candidate order")
    return pool, {"inventory": description, "gross_unused_candidates": len(eligible), "GETs": 0, "objects": client.ledger}


def selected_gate(data, cfg):
    rows = data["screened"]
    pool = cfg["candidates_in_order"]
    n = cfg["enrollment"]["required_targets"]
    require(len(rows) <= len(pool) and [{k: r[k] for k in ID_FIELDS} for r in rows]
            == [{k: r[k] for k in ID_FIELDS} for r in pool[:len(rows)]], "Screen did not respect the frozen prefix of candidates")
    eligible = [r for r in rows if r["disposition"] == "eligible"]
    require(len(eligible) <= n and (len(eligible) < n or rows[-1] is eligible[-1]), "Screen continued after the first six admissions")
    resolved = {"eligible", "bpod_gate_fail", "behavior_or_anchor_gate_fail", "no_eligible_window"}
    def resolved_disposition(value):
        return (value in resolved or value.startswith("ap_rms_proxy_insufficient:")
                or value.startswith("intake: ") and all(
                    re.fullmatch(r"[a-z_]+: (?:missing|ambiguous|object exceeds size cap)", item)
                    for item in value.removeprefix("intake: ").split("; ")))

    unresolved = any(not resolved_disposition(r["disposition"]) for r in rows)
    complete = len(eligible) == n and not unresolved
    return eligible, complete


def metadata_receipts(data):
    records = {}
    for item in data["transport"]["objects"]:
        if "passingSpikes.table" not in item.get("url", ""):
            continue
        require(item.get("purpose") in META and "byte_range_half_open" in item, "Screening accessed a sorted event payload")
        key = (item["url"], item["purpose"])
        require(key not in records, "Duplicate header or footer receipt in screening")
        records[key] = item
    return records


def range_plan(row, cfg, bucket, screen_receipts):
    """Reconcile named candidate, first-window decision and exact byte capabilities."""
    selected = row["selected"]
    attempts = row["attempts"]
    enroll, caps = cfg["enrollment"], cfg["transport"]
    grid = admission.candidate_windows(enroll)
    require(attempts and selected == attempts[-1] and not any(t["eligible"] for t in attempts[:-1])
            and [t["windows_s_half_open"] for t in attempts] == grid[:len(attempts)] and selected["eligible"]
            and row["bpod"]["bpod_pass"] and selected["ap_anchors_cover"] and set(row["sidecars"]) == set(temporal.SIDECARS)
            and len(selected["behavior_coverage"]) == 3
            and all(x["wheel_coverage_pass"] and x["task_coverage_pass"]
                    and x["complete_trials"] >= enroll["min_complete_trials_per_phase"] for x in selected["behavior_coverage"]),
            "A selected mouse did not use its first time-qualified split")
    groups = sorted({g for p in selected["row_groups_per_window"] for g in p})
    require(len(selected["row_groups_per_window"]) == 3 and all(selected["row_groups_per_window"])
            and groups and groups[0] >= 0 and len(groups) <= caps["max_projected_row_groups_per_target"], "Unbounded selected row groups")
    planned = selected["planned_ranges"]
    require([(r["row_group"], r["purpose"]) for r in planned] == [(g, k) for g in groups for k in temporal.SORT_FIELDS],
            "Planned columns are not the exact selected event projection")
    asset, footer = row["asset"], row["footer"]
    url = bucket + quote(asset["key"], safe="/")
    total = asset["size"]
    offset = total + 4 - footer["metadata_bytes"]
    spans = sorted(r["byte_range_half_open"] for r in planned)
    require(12 < footer["metadata_bytes"] <= caps["max_footer_bytes"] + 4 and total <= caps["max_sort_logical_object_bytes"]
            and all(4 <= a < b <= offset for a, b in spans) and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
            and sum(b - a for a, b in spans) + footer["metadata_bytes"] == selected["projected_bytes"]
            <= min(footer["upper_bytes"], caps["max_projected_bytes_per_target"]), "Invalid sealed byte extents")
    old = {}
    for part, span in zip(META, ([0, 4], [total - 8, total], [offset, total - 8]), strict=True):
        receipt = screen_receipts.get((url, part))
        require(receipt is not None and receipt["listed_etag"] == asset["etag"] and receipt["object_bytes"] == total
                and receipt["byte_range_half_open"] == span and receipt["bytes"] == span[1] - span[0], "Missing exact header/footer identity")
        old[part] = receipt
    allowed = {(url, f"bytes={a}-{b-1}"): asset["etag"] for a, b in
               spans + [old[k]["byte_range_half_open"] for k in META]}
    return old, allowed


def runner_pins():
    return {str(p.relative_to(contract.ROOT)): temporal._sha(p) for p in
            (Path(__file__).resolve(), Path(assay.__file__).resolve())}


def screen(cfg, base, cache, registry_cache, exposure):
    pool, registry = ranked_pool(cfg, base, registry_cache)
    b = cfg["transport"]
    client = IBLClient(cache, base, b, b["screen_max_http_gets"], b["screen_max_total_bytes"],
                       prefixes=tuple(m0._prefix(row) for row, _ in pool))
    rows = admission.screen(cfg, base, pool, client)
    out = {"schema": SPLIT, "protocol": PROTOCOL, "runner_sha256": runner_pins(), "excluded_identities": exposure,
           "registry": registry, "screened": rows, "transport": {"GETs": client.request_count, "bytes": client.bytes_received,
              "objects": client.ledger, "opens": client.opens}, "event_rows_opened": 0}
    selected, complete = selected_gate(out, cfg)
    out.update(admission_complete=complete, subjects=[r["subject"] for r in selected])
    metadata = metadata_receipts(out)
    for row in selected:
        range_plan(row, cfg, client.bucket, metadata)
    return out


def score_mouse(row, cfg, base, cache, plan):
    caps, enroll = cfg["transport"], cfg["enrollment"]
    target, meta = row["selected"], row["footer"]
    old, allowed = plan
    client = IBLClient(cache, base, caps, len(allowed) + 4, target["projected_bytes"], allowed=allowed)
    offline = src.PublicSources(cache, client.bucket, {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1})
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
                    "max_sorted_projected_bytes": caps["max_projected_bytes_per_target"]}
        policy = {"max_sorted_range_bytes": caps["max_sort_logical_object_bytes"], "max_footer_bytes": caps["max_footer_bytes"]}
        with TemporaryFile(dir=cache) as spool:
            view = ranges.SpikeProjection(client, asset, spool, policy, meta["sha256"], meta["upper_bytes"])
            require([r["purpose"] for r in client.ledger] == list(META)
                    and all(r == old[r["purpose"]] for r in client.ledger), "Versioned Parquet metadata changed from screening")
            groups = temporal._plan_groups(view, result["windows_s_half_open"], followup)
            expected = replay._check_ranges(view, meta, groups, target, caps, asset)
            replay._fetch_ranges(view, client, expected, asset)
            require(client.bytes_received == target["projected_bytes"] and len(client.ledger) == len(allowed),
                    "Signal transport did not reconcile with exact projected bytes")
            loaded = replay._load_events(view, groups)
        phases = []
        for window, g in zip(result["windows_s_half_open"], groups, strict=True):
            t, _, c, ap = replay._clip_phase(loaded, g, window, gate, fs, knots, row["ap_anchor_span_s"])
            phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
        panel, support = replay.fit_panel(phases[0]["clusters"], row["qualified_units"], enroll["regions"],
                                          enroll["units_per_region"], enroll["fit_min_spikes_per_unit"])
        result.update(panel=panel, fit_support=support, ap=[p["ap"] for p in phases], bpod=bpod)
        result["assay"] = assay.evaluate(phases, panel, cfg["assay"])
        result["engineering_pass"] = True
    except (src.IntakeError, OSError, ArrowInvalid, np.linalg.LinAlgError) as exc:
        result["issue"] = str(exc)
    result["transport"] = {"GETs": client.request_count, "bytes": client.bytes_received, "offline_GETs": offline.request_count,
                           "ranges": client.ledger, "opens": client.opens}
    return result


def score(cfg, base, cache, sealed, split_pin, exposure):
    require(sealed["schema"] == SPLIT and sealed["protocol"] == PROTOCOL and sealed["runner_sha256"] == runner_pins()
            and sealed["event_rows_opened"] == 0 and sealed["excluded_identities"] == exposure,
            "Only the committed pre-signal split from this exact runner is admissible")
    selected, complete = selected_gate(sealed, cfg)
    require(sealed["subjects"] == [r["subject"] for r in selected] and sealed["admission_complete"] == complete,
            "Sealed cohort status does not reconcile")
    old_transport, limits = sealed["transport"], cfg["transport"]
    require(old_transport["GETs"] == len(old_transport["opens"]) <= limits["screen_max_http_gets"]
            and old_transport["bytes"] <= limits["screen_max_total_bytes"] and sealed["registry"]["GETs"] == 0,
            "Metadata split exceeded its locked transport bounds")
    metadata = metadata_receipts(sealed)
    plans = [range_plan(r, cfg, base["sources"]["bucket"], metadata) for r in selected]
    require(sum(len(p[1]) + 4 for p in plans) <= limits["run_max_http_gets"]
            and sum(r["selected"]["projected_bytes"] for r in selected) <= limits["run_max_total_bytes"], "Signal budget is overcommitted")
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(score_mouse, row, cfg, base, cache, plan) for row, plan in zip(selected, plans, strict=True)]
        rows = []
        for task in tasks:
            r = task.result()
            rows.append(r)
            print(f'[M3 short] {r["subject"]}: {"PASS" if r["engineering_pass"] else r["issue"]}', flush=True)
    totals = {key: sum(r["transport"][key] for r in rows) for key in ("GETs", "bytes", "offline_GETs")}
    require(totals["GETs"] <= limits["run_max_http_gets"] and totals["bytes"] <= limits["run_max_total_bytes"]
            and totals["offline_GETs"] == 0, "Signal run exceeded its locked transport bounds")
    return {"schema": "magi_hg.m3_ibl.short_replication.result.v1", "protocol": PROTOCOL, "split": split_pin,
            "runner_sha256": runner_pins(), "versions": {p: version(p) for p in ("numpy", "pyarrow")},
            "exposures": exposure, "admission_complete": complete, "animals": rows, "transport": totals,
            "acceptance": assay.verdict(rows, cfg, complete), "automatic_promotion": "none"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("screen", "score"))
    cache = Path.home() / "Library/Caches/magi-hg"
    parser.add_argument("--cache", type=Path, default=cache / "ibl-m3-short-replication-v1")
    parser.add_argument("--registry-cache", type=Path, default=cache / "ibl-m0-v1")
    parser.add_argument("--split-sha256")
    parser.add_argument("--split-commit")
    args = parser.parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    path = contract.ROOT / cfg["artifacts"]["split" if args.action == "screen" else "result"]
    require(not path.exists() and not path.is_symlink(), "A frozen short-replication artifact cannot be overwritten")
    require(args.cache.resolve() == (cache / "ibl-m3-short-replication-v1").resolve()
            and not args.cache.is_symlink() and args.cache.resolve() != args.registry_cache.resolve(), "Use only the private short-repeat cache")
    base, exposure = materials(cfg)
    started = datetime.now(timezone.utc).isoformat()
    if args.action == "screen":
        args.cache.mkdir(mode=0o700, exist_ok=True)
        out = screen(cfg, base, args.cache, args.registry_cache, exposure)
        status = {"admitted": out["subjects"], "complete": out["admission_complete"], "screened": len(out["screened"])}
    else:
        require(args.split_sha256 and args.split_commit and re.fullmatch(r"[0-9a-f]{64}", args.split_sha256)
                and re.fullmatch(r"[0-9a-f]{40}", args.split_commit), "Pass the separately committed split identity before reading events")
        pin = {"path": cfg["artifacts"]["split"], "sha256": args.split_sha256, "commit": args.split_commit}
        out = score(cfg, base, args.cache, contract.pinned_json(pin), pin, exposure)
        status = {"engineering": out["acceptance"]["engineering_complete"], "decision": out["acceptance"]["decision"]}
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({**out, "started_at_utc": started}, indent=2, allow_nan=False) + "\n")
    print(f"[M3 short] {path.relative_to(contract.ROOT)}: {json.dumps(status)}", flush=True)


if __name__ == "__main__":
    main()
