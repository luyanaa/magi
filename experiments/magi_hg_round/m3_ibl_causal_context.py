"""Replay the locked causal behavior comparisons on archived IBL acquisitions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException, parse_headers
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.parse import urlsplit

import numpy as np

from . import launch_contract as contract
from . import m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay
from . import m3_ibl_causal_context_assay as assay
from . import m3_ibl_launch_intake as intake, m3_ibl_short_replication as short

PROTOCOL = {"path": "results/magi_hg/m3_ibl_causal_context_v1_protocol.json",
            "sha256": "da2e36ceccde84a1b1eefe6e909bf3312591c71422c451ade59475e9d7e202af",
            "commit": "0756235e2d726a14743b6b243334733969303f56"}
CONTINUATION = {"path": "results/magi_hg/m3_ibl_causal_context_v1_transport_continuation.json",
                "sha256": "823ce47df6db9a290da9c92e71cc3418f492f47491d734a1d43f6e44619426e3",
                "commit": "50ee94bf679fc3fb0136091d90ffad4a93ae4344"}
_need = short.require


class CurlBody:
    def __init__(self, url, status, headers, stream):
        self.url, self.status, self.headers, self.stream = url, status, headers, stream

    def geturl(self):
        return self.url

    def read(self, size):
        return self.stream.read1(size)


class CurlRanges(src.PublicSources):
    """Bounded direct curl transport; SHA-256 is checked by ReceiptProjection."""
    def __init__(self, root, bucket, cap, settings, receipts):
        self.settings = settings
        self.expected = {(r["url"], f'bytes={r["byte_range_half_open"][0]}-{r["byte_range_half_open"][1] - 1}'): r
                         for r in receipts}
        self.opens = []
        super().__init__(root, bucket, {"max_http_gets": len(receipts) + cap["max_open_retries_per_mouse"],
                                       "max_total_bytes": sum(r["bytes"] for r in receipts)})

    @contextmanager
    def _open(self, request):
        headers = {k.lower(): v for k, v in request.header_items()}
        url = request.full_url
        key = (url, headers.get("range"))
        want = self.expected.get(key)
        endpoint = urlsplit(url)
        _need(want is not None and endpoint.scheme == "https" and endpoint.netloc == urlsplit(self.bucket).netloc
              and not endpoint.query and not endpoint.fragment and request.get_method() == "GET"
              and headers.get("if-match") == want["listed_etag"] and headers.get("accept-encoding") == "identity",
              "Curl continuation received an unregistered or unversioned IBL range")
        settings = self.settings
        length = str(want["bytes"])
        bounds = key[1].removeprefix("bytes=")
        command = [settings["direct_anonymous_https_client"], "-q", "--noproxy", "*", "--proto", "=https",
                   "--http1.1", "--silent", "--include", "--no-buffer",
                   "--connect-timeout", str(settings["connect_timeout_s"]),
                   "--speed-time", str(settings["zero_throughput_timeout_s"]), "--speed-limit", "1",
                   "--max-time", str(settings["absolute_transfer_timeout_s"]), "--max-filesize", length,
                   "--range", bounds, "--header", f'If-Match: {want["listed_etag"]}',
                   "--header", "Accept-Encoding: identity", url]
        for attempt in (1, 2):
            _need(self.request_count < self.budget["max_http_gets"], "Frozen curl request cap exceeded")
            start_count = self.bytes_received
            receipt = {"url": url, "range": key[1], "attempt": attempt, "status": None}
            self.opens.append(receipt)
            self.request_count += 1
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
                try:
                    line = process.stdout.readline(256)
                    if not line:
                        rc = process.wait()
                        receipt["curl_rc"] = rc
                        if attempt == 1 and rc in (28, 35, 52, 56):
                            continue
                        raise src.IntakeError(f"No header for sealed {want['purpose']} range (curl status {rc})")
                    match = re.fullmatch(rb"HTTP/1\.1 ([0-9]{3})[^\r\n]*\r?\n", line)
                    _need(match is not None, "Curl returned malformed HTTP status")
                    status = int(match[1])
                    receipt["status"] = status
                    try:
                        meta = parse_headers(process.stdout)
                    except HTTPException as exc:
                        raise src.IntakeError("Curl returned malformed HTTP headers") from exc
                    _need(status == 206 and meta.get("Content-Length") == length
                          and meta.get("ETag") == want["listed_etag"] and meta.get("Content-Encoding", "identity") == "identity"
                          and meta.get("Content-Range") == f'bytes {bounds}/{want["object_bytes"]}',
                          "Curl HTTP metadata differ from the exact archived range")
                    yield CurlBody(url, status, meta, process.stdout)
                    rc = process.wait()
                    receipt["curl_rc"] = rc
                    _need(rc == 0, f"Sealed {want['purpose']} body did not complete (curl status {rc}); not retried")
                    return
                finally:
                    receipt["body_bytes"] = self.bytes_received - start_count
                    if process.poll() is None:
                        process.kill()


class ReceiptProjection(ranges.SpikeProjection):
    """Authenticate each range against the first successful read before decoding."""
    def __init__(self, client, asset, spool, policy, footer, receipts):
        self.expected = {tuple(r["byte_range_half_open"]): r for r in receipts}
        self.verified = set()
        super().__init__(client, asset, spool, policy, footer["sha256"], footer["upper_bytes"])

    def _fetch(self, start, end, *, purpose, group=None):
        key = (start, end)
        archived = self.expected.get(key)
        _need(archived is not None and key not in self.verified and archived["purpose"] == purpose
              and archived["row_group"] == group, "Parser requested an unsealed or repeated extent")
        super()._fetch(start, end, purpose=purpose, group=group)
        _need(self.client.ledger[-1] == archived, "Fetched IBL extent does not match the archived SHA-256 receipt")
        self.verified.add(key)


def sidecar_paths(cache, row):
    """Verify local files without creating/updating anything in the prior cache."""
    files = {}
    for slot in temporal.SIDECARS:
        r = row["sidecars"][slot]
        key = sha256(r["url"].encode()).hexdigest() + Path(urlsplit(r["url"]).path).suffix
        p = cache / key
        _need(p.is_file() and not p.is_symlink(), f"Previously pinned offline IBL sidecar missing: {slot}")
        src.PublicSources._inspect(p, r["bytes"], r["bytes"], r["sha256"], None)
        files[slot] = p
    return files


def inputs(cfg):
    source = cfg["sources"]
    for rel, h in source["code_sha256"].items():
        _need(temporal._sha(contract.ROOT / rel) == h, f"Frozen dependency changed: {rel}")
    old_cfg, split, old, dev, base = (contract.pinned_json(source[k]) for k in
                                      ("short_protocol", "short_split", "short_result", "development_protocol", "base"))
    _need(old["protocol"] == source["short_protocol"] and old["split"] == source["short_split"]
          and split["schema"] == short.SPLIT and split["protocol"] == source["short_protocol"]
          and split["event_rows_opened"] == 0 and old["acceptance"]["primary_short_repeat_supported"]
          and not old["acceptance"]["technical_5s_guard_pass"], "The inherited acquisition or frozen short-only policy does not reconcile")
    selected, complete = short.selected_gate(split, old_cfg)
    subjects = cfg["cohort_order"]
    _need(complete and split["subjects"] == subjects == [r["subject"] for r in selected] == [a["subject"] for a in old["animals"]]
          and not set(subjects).intersection(dev["cohort"]), "Cohort overlaps the M3-v2 behavior animals or is not the sealed roster")
    remote_cap = cfg["transport"]
    meta = short.metadata_receipts(split)
    jobs = []
    for row, ref in zip(selected, old["animals"], strict=True):
        _need(ref["engineering_pass"] and all(ref[k] == row[k] for k in ("eid", "pid", "lab"))
              and ref["windows_s_half_open"] == row["selected"]["windows_s_half_open"], "Archived session or window changed")
        frozen_meta, plan = short.range_plan(row, old_cfg, base["sources"]["bucket"], meta)
        observed = ref["transport"]["ranges"]
        allow = {(r["url"], f'bytes={r["byte_range_half_open"][0]}-{r["byte_range_half_open"][1] - 1}'): r["listed_etag"] for r in observed}
        _need(len(allow) == len(observed) and plan == allow and all(r == frozen_meta[r["purpose"]] for r in observed if r["purpose"] in short.META)
              and all(len(r["sha256"]) == 64 for r in observed) and sum(r["bytes"] for r in observed) == row["selected"]["projected_bytes"],
              "Prior successful byte receipts differ from the sealed projection")
        jobs.append((row, ref))
    requests = sum(len(ref["transport"]["ranges"]) for _, ref in jobs)
    _need(requests == 42 and requests + len(jobs) * remote_cap["max_open_retries_per_mouse"] <= remote_cap["max_gets"]
          and sum(r["selected"]["projected_bytes"] for r, _ in jobs) == remote_cap["max_bytes"],
          "Upstream byte plan differs from the registered contract")
    return old_cfg, base, jobs


def load_phases(row, ref, old_cfg, base, remote, scratch, fs, knots):
    transport = old_cfg["transport"]
    selected, footer, asset = row["selected"], row["footer"], src.Asset(**row["asset"])
    followup = {"row_groups_per_window": selected["row_groups_per_window"], "sorted_projected_bytes": selected["projected_bytes"],
                "max_sorted_projected_bytes": transport["max_projected_bytes_per_target"]}
    policy = {"max_sorted_range_bytes": transport["max_sort_logical_object_bytes"], "max_footer_bytes": transport["max_footer_bytes"]}
    windows = selected["windows_s_half_open"]
    expected = ref["transport"]["ranges"]
    with TemporaryFile(dir=scratch) as spool:
        view = ReceiptProjection(remote, asset, spool, policy, footer, expected)
        groups = temporal._plan_groups(view, windows, followup)
        projection = replay._check_ranges(view, footer, groups, selected, transport, asset)
        replay._fetch_ranges(view, remote, projection, asset)
        _need(view.verified == view.expected.keys() and remote.bytes_received == selected["projected_bytes"],
              "Not all and only archived ranges were verified before event decoding")
        loaded = replay._load_events(view, groups)
    phases = []
    for window, group in zip(windows, groups, strict=True):
        t, _, c, ap = replay._clip_phase(loaded, group, window, base["clock_gate"], fs, knots, row["ap_anchor_span_s"])
        phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
    enroll = old_cfg["enrollment"]
    panel, support = replay.fit_panel(phases[0]["clusters"], row["qualified_units"], enroll["regions"],
                                      enroll["units_per_region"], enroll["fit_min_spikes_per_unit"])
    _need(panel == ref["panel"] and support == ref["fit_support"] and [p["ap"] for p in phases] == ref["ap"],
          "Restored AP samples or fit-only 40-unit panel differ from the archive")
    return phases, panel


def one_mouse(job, cfg, old_cfg, base, cache, scratch, continuation):
    from pyarrow import ArrowInvalid

    row, ref = job
    windows = row["selected"]["windows_s_half_open"]
    cap = cfg["transport"]
    remote = CurlRanges(scratch, base["sources"]["bucket"], cap, continuation, ref["transport"]["ranges"])
    result = {"subject": row["subject"], "eid": row["eid"], "pid": row["pid"], "lab": row["lab"],
              "windows_s_half_open": windows, "engineering_pass": False}
    try:
        files = sidecar_paths(cache, row)
        behavior = intake._read_behavior(files, windows, base["clock_gate"])
        fs, knots = intake._knots(files)
        _need(behavior["bpod"] == ref["bpod"] == row["bpod"] and behavior["covers"] == row["selected"]["behavior_coverage"],
              "Original AP/Bpod, wheel, or task phase eligibility changed")
        phases, panel = load_phases(row, ref, old_cfg, base, remote, scratch, fs, knots)
        result.update(panel=panel, ap=[p["ap"] for p in phases], bpod=behavior["bpod"], offline_sidecars=len(files))
        result["assay"] = assay.evaluate(phases, panel, behavior, ref["assay"]["arms"], cfg)
        result["engineering_pass"] = True
    except (src.IntakeError, OSError, ArrowInvalid, np.linalg.LinAlgError) as exc:
        result["issue"] = str(exc)
    result["transport"] = {"GETs": remote.request_count, "bytes": remote.bytes_received, "ranges": remote.ledger,
                           "opens": remote.opens}
    return result


def main():
    cfg = contract.pinned_json(PROTOCOL)
    transport_lock = contract.pinned_json(CONTINUATION)
    settings = transport_lock["continuation"]
    _need(transport_lock["parent_protocol"] == PROTOCOL
          and all(settings[k] == cfg["transport"][k] for k in ("max_gets", "max_bytes"))
          and settings["connect_timeout_s"] == cfg["transport"]["socket_timeout_s"],
          "Transport continuation changed the frozen protocol")
    recorded = cfg["runtime"]
    packages = {"python": platform.python_version(), "numpy": version("numpy"), "pyarrow": version("pyarrow")}
    _need(all(recorded[k] == v for k, v in packages.items()), "Python/NumPy/PyArrow differ from the locked runtime")
    out = contract.ROOT / cfg["artifacts"]["result"]
    _need(not out.exists() and not out.is_symlink(), "The causal context artifact cannot be overwritten")
    old_cfg, base, jobs = inputs(cfg)
    cache = Path.home() / "Library/Caches/magi-hg" / cfg["transport"]["cache_dir_name"]
    _need(cache.is_dir() and not cache.is_symlink(), "The frozen offline sidecar cache is missing")
    began = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(prefix="magi-ibl-context-") as temp, ThreadPoolExecutor(max_workers=settings["max_in_flight"]) as pool:
        futures = [pool.submit(one_mouse, job, cfg, old_cfg, base, cache, Path(temp), settings) for job in jobs]
        by_subject = {}
        for future in as_completed(futures):
            a = future.result()
            by_subject[a["subject"]] = a
            print(f'[M3 context] {a["subject"]}: {"PASS" if a["engineering_pass"] else a["issue"]}', flush=True)
        animals = [by_subject[s] for s in cfg["cohort_order"]]
    totals = {k: sum(a["transport"][k] for a in animals) for k in ("GETs", "bytes")}
    totals.update(offline_sidecar_GETs=0, offline_sidecars=sum(a.get("offline_sidecars", 0) for a in animals))
    _need(totals["GETs"] <= cfg["transport"]["max_gets"] and totals["bytes"] <= cfg["transport"]["max_bytes"],
          "Global causal context transport exceeded its cap")
    verdict = assay.verdict(animals, cfg)
    result = {"schema": "magi_hg.m3_ibl.causal_context.result.v1", "protocol": PROTOCOL, "sources": cfg["sources"],
              "transport_continuation": CONTINUATION,
              "runner_sha256": {str(p.relative_to(contract.ROOT)): temporal._sha(p) for p in
                                 (Path(__file__).resolve(), Path(assay.__file__).resolve())},
              "started_at_utc": began, "runtime": packages, "animals": animals, "transport": totals, "verdict": verdict}
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f'[M3 context] primary_replication_supported={verdict["primary_replication_supported"]} ({out.name})', flush=True)


if __name__ == "__main__":
    main()
