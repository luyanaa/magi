"""Replay the locked causal behavior comparisons on archived IBL acquisitions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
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
_need = short.require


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
        jobs.append((row, ref, allow))
    _need(sum(len(plan) for _, _, plan in jobs) == 42 and sum(len(plan) + remote_cap["max_open_retries_per_mouse"] for _, _, plan in jobs) <= remote_cap["max_gets"]
          and sum(r["selected"]["projected_bytes"] for r, _, _ in jobs) == remote_cap["max_bytes"], "Upstream byte plan differs from the registered contract")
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


def one_mouse(job, cfg, old_cfg, base, cache, scratch):
    from pyarrow import ArrowInvalid

    row, ref, plan = job
    windows = row["selected"]["windows_s_half_open"]
    cap = cfg["transport"]
    remote = short.IBLClient(scratch, base, cap, len(plan) + cap["max_open_retries_per_mouse"],
                             row["selected"]["projected_bytes"], allowed=plan)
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
    recorded = cfg["runtime"]
    packages = {"python": platform.python_version(), "numpy": version("numpy"), "pyarrow": version("pyarrow")}
    _need(all(recorded[k] == v for k, v in packages.items()), "Python/NumPy/PyArrow differ from the locked runtime")
    out = contract.ROOT / cfg["artifacts"]["result"]
    _need(not out.exists() and not out.is_symlink(), "The causal context artifact cannot be overwritten")
    old_cfg, base, jobs = inputs(cfg)
    cache = Path.home() / "Library/Caches/magi-hg" / cfg["transport"]["cache_dir_name"]
    _need(cache.is_dir() and not cache.is_symlink(), "The frozen offline sidecar cache is missing")
    began = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(prefix="magi-ibl-context-") as temp, ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(one_mouse, job, cfg, old_cfg, base, cache, Path(temp)) for job in jobs]
        animals = []
        for future in futures:
            a = future.result()
            animals.append(a)
            print(f'[M3 context] {a["subject"]}: {"PASS" if a["engineering_pass"] else a["issue"]}', flush=True)
    totals = {k: sum(a["transport"][k] for a in animals) for k in ("GETs", "bytes")}
    totals.update(offline_sidecar_GETs=0, offline_sidecars=sum(a.get("offline_sidecars", 0) for a in animals))
    _need(totals["GETs"] <= cfg["transport"]["max_gets"] and totals["bytes"] <= cfg["transport"]["max_bytes"],
          "Global causal context transport exceeded its cap")
    verdict = assay.verdict(animals, cfg)
    result = {"schema": "magi_hg.m3_ibl.causal_context.result.v1", "protocol": PROTOCOL, "sources": cfg["sources"],
              "runner_sha256": {str(p.relative_to(contract.ROOT)): temporal._sha(p) for p in
                                 (Path(__file__).resolve(), Path(assay.__file__).resolve())},
              "started_at_utc": began, "runtime": packages, "animals": animals, "transport": totals, "verdict": verdict}
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f'[M3 context] primary_replication_supported={verdict["primary_replication_supported"]} ({out.name})', flush=True)


if __name__ == "__main__":
    main()
