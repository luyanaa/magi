"""Opt-in PI3 neural runner over the 42 already awarded, frozen IBL byte ranges.

The runner never opens a network connection.  It consumes a caller-supplied
directory of files named by the lowercase SHA-256 of the exact archived range
body, verifies every byte against the locked receipts, then reconstructs the
same six animals, 40-unit panel, AP/Bpod gates and evaluation origins used by
the archived M3 causal-context run.  It finally scores the three PI3 arms:
behavior-only, behavior plus current-neural correction and behavior plus the
same-width 37 s past-shifted neural control.

Usage:
  python -m experiments.magi_hg_round.pi3_ibl_neural --audit-only [--range-cache DIR]
  python -m experiments.magi_hg_round.pi3_ibl_neural --enable-frozen-ranges --range-cache DIR
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0
from . import m1_ibl_temporal as temporal
from . import m2_ibl_v3_replay as replay
from . import m3_ibl_causal_context as context
from . import m3_ibl_launch_intake as intake
from . import pi3_ibl_assay as assay

PROTOCOL = {"path": "results/magi_hg/pi3_ibl_v1_1_protocol.json",
            "sha256": "2067b416c56da5a2ba74264620cbe5646e365ed0dd0d284d2339c3810fb9f55b"}
M0 = {"path": "results/magi_hg/m0_ibl_v1_protocol.json",
      "sha256": "afbe22e4e8534c23ec0eac3f863922a53a55eaeff02d4bc48ea843658a685a82"}
SIDECAR_ROOT = Path("~/Library/Caches/magi-hg/ibl-m3-short-replication-v1")
RANGE_BYTES = 113434412
RANGE_COUNT = 42
UNIQUE_COUNT = 36


def _sha_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class LocalRanges:
    """Serve only pre-verified range files; zero network and zero writes."""

    def __init__(self, root: Path, bucket: str, receipts: list[dict], total: int):
        self.root, self.bucket = root, bucket
        self.expected = {}
        for row in receipts:
            lo, hi = row["byte_range_half_open"]
            key = (row["url"], f"bytes={lo}-{hi - 1}")
            assay.require(key not in self.expected, "Duplicate archived neural range receipt")
            self.expected[key] = row
        self.total = int(total)
        self.ledger: list[dict] = []
        self.opens: list[dict] = []
        self.request_count = 0
        self.bytes_received = 0
        self.unique = {}
        for row in receipts:
            self.unique.setdefault(row["sha256"], row)
        assay.require(len(self.unique) == UNIQUE_COUNT and len(receipts) == RANGE_COUNT
                      and sum(row["bytes"] for row in receipts) == RANGE_BYTES == self.total,
                      "The neural receipt manifest is not the frozen 42-range / 113,434,412-byte plan")
        for digest, row in self.unique.items():
            path = root / digest
            assay.require(path.is_file() and not path.is_symlink(), f"Missing local verified range {digest}")
            assay.require(path.stat().st_size == row["bytes"], f"Local range length differs from receipt {digest}")
            assay.require(_sha_file(path) == digest, f"Local range digest differs from receipt {digest}")

    @contextmanager
    def _open(self, request):
        headers = {key.lower(): value for key, value in request.header_items()}
        key = (request.full_url, headers.get("range"))
        row = self.expected.get(key)
        assay.require(row is not None, "The projection requested an unsealed local range")
        assay.require(request.get_method() == "GET" and headers.get("if-match") == row["listed_etag"]
                      and headers.get("accept-encoding") == "identity",
                      "The projection changed the archived version header")
        path = self.root / row["sha256"]
        lo, hi = row["byte_range_half_open"]
        self.request_count += 1
        self.opens.append({"url": row["url"], "range": key[1]})
        with path.open("rb") as body:
            response = SimpleNamespace(
                status=206,
                geturl=lambda: row["url"],
                headers={"Content-Length": str(row["bytes"]), "ETag": row["listed_etag"],
                         "Content-Encoding": "identity",
                         "Content-Range": f"bytes {lo}-{hi - 1}/{row['object_bytes']}"},
                read=body.read,
            )
            yield response

    def _read(self, stream, size: int):
        remaining = int(size)
        while remaining:
            chunk = stream.read(min(1 << 20, remaining))
            if not chunk:
                break
            self.bytes_received += len(chunk)
            remaining -= len(chunk)
            yield chunk
        assay.require(remaining == 0, "A local verified range ended before its locked length")


def sidecars(row: dict, root: Path) -> tuple[dict, dict]:
    files, receipts = {}, {}
    for slot, pin in row["sidecars"].items():
        key = hashlib.sha256(pin["url"].encode()).hexdigest() + Path(urlsplit(pin["url"]).path).suffix
        path = root / key
        assay.require(path.is_file() and not path.is_symlink(), f"Missing pinned sidecar {slot} for {row['subject']}")
        count, digest = intake.src.PublicSources._inspect(path, pin["bytes"], pin["bytes"], pin["sha256"], None)
        files[slot] = path
        receipts[slot] = {"bytes": int(count), "sha256": digest}
    return files, receipts


def manifest(causal: dict, cohort: list[str]) -> dict:
    animals = {row["subject"]: row for row in causal["animals"]}
    assay.require([row["subject"] for row in causal["animals"]] == cohort,
                  "The archived causal animal order differs from the PI3 cohort")
    receipts, per_subject = [], {}
    for subject in cohort:
        rows = animals[subject]["transport"]["ranges"]
        per_subject[subject] = len(rows)
        for row in rows:
            receipts.append({**row, "subject": subject})
    unique = {}
    for row in receipts:
        unique.setdefault(row["sha256"], row)
    assay.require(len(receipts) == RANGE_COUNT and len(unique) == UNIQUE_COUNT
                  and sum(row["bytes"] for row in receipts) == RANGE_BYTES,
                  "The archived neural manifest changed")
    return {"receipts": receipts, "per_subject": per_subject,
            "unique": [{"sha256": row["sha256"], "bytes": row["bytes"],
                        "object_bytes": row["object_bytes"], "url": row["url"],
                        "byte_range_half_open": row["byte_range_half_open"],
                        "purpose": row["purpose"], "row_group": row["row_group"],
                        "subjects": sorted({r["subject"] for r in receipts if r["sha256"] == row["sha256"]})}
                       for row in unique.values()],
            "bytes": RANGE_BYTES}


def range_status(files: dict, cache: Path | None) -> dict:
    present, missing = [], []
    for row in files["unique"]:
        path = (cache / row["sha256"]) if cache is not None else None
        if path is not None and path.is_file() and not path.is_symlink() \
                and path.stat().st_size == row["bytes"] and _sha_file(path) == row["sha256"]:
            present.append(row["sha256"])
        else:
            missing.append(row["sha256"])
    return {"cache": str(cache) if cache is not None else None,
            "present": len(present), "missing": len(missing),
            "present_sha256": present, "missing_sha256": missing,
            "rule": "files must be named by the lowercase SHA-256 of the exact range body and have the receipt length"}


def load_phases(row, ref, short, base, client, scratch, fs, knots):
    selected, footer = row["selected"], row["footer"]
    asset = intake.src.Asset(**row["asset"])
    transport = short["transport"]
    followup = {"row_groups_per_window": selected["row_groups_per_window"],
                "sorted_projected_bytes": selected["projected_bytes"],
                "max_sorted_projected_bytes": transport["max_projected_bytes_per_target"]}
    policy = {"max_sorted_range_bytes": transport["max_sort_logical_object_bytes"],
              "max_footer_bytes": transport["max_footer_bytes"]}
    windows = selected["windows_s_half_open"]
    expected = ref["transport"]["ranges"]
    with TemporaryFile(dir=scratch) as spool:
        view = context.ReceiptProjection(client, asset, spool, policy, footer, expected)
        groups = temporal._plan_groups(view, windows, followup)
        projection = replay._check_ranges(view, footer, groups, selected, transport, asset)
        replay._fetch_ranges(view, client, projection, asset)
        assay.require(view.verified == view.expected.keys(), "Not all archived neural ranges were verified")
        assay.require(view.received == selected["projected_bytes"], "The local neural projection changed bytes")
        loaded = replay._load_events(view, groups)
    phases = []
    for window, group in zip(windows, groups, strict=True):
        t, _, c, ap = replay._clip_phase(loaded, group, window, base["clock_gate"], fs, knots,
                                         row["ap_anchor_span_s"])
        phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
    enroll = short["enrollment"]
    panel, support = replay.fit_panel(phases[0]["clusters"], row["qualified_units"], enroll["regions"],
                                      enroll["units_per_region"], enroll["fit_min_spikes_per_unit"])
    assay.require(panel == ref["panel"] and support == ref["fit_support"],
                  "The reconstructed 40-unit panel differs from the archived causal run")
    assay.require([phase["ap"] for phase in phases] == ref["ap"],
                  "A reconstructed per-phase AP map differs from the archive")
    return phases, panel


def run_mouse(row, ref, short, base, client, scratch, local_result, horizons, sidecar_root: Path) -> dict:
    files, receipts = sidecars(row, sidecar_root)
    wheel_t = np.load(files["wheel_t"], allow_pickle=False)
    wheel_x = np.load(files["wheel_x"], allow_pickle=False)
    t, x = assay._wheel(wheel_t, wheel_x)
    bpod_intervals = np.load(files["bpod"], allow_pickle=False)
    fs, knots = intake._knots(files)
    trials = m0._read_trials(files["trial"])
    observed = m0._bpod_alignment(trials["intervals_0"], bpod_intervals, base["clock_gate"])
    assay.require(observed["bpod_pass"] is True and observed["bpod_rows"] == ref["bpod"]["bpod_rows"]
                  and abs(observed["bpod_rate"] - ref["bpod"]["bpod_rate"]) <= 1e-12
                  and abs(observed["bpod_p95_s"] - ref["bpod"]["bpod_p95_s"]) <= 1e-9,
                  f"Bpod alignment differs from the archive for {row['subject']}")
    windows = row["selected"]["windows_s_half_open"]
    covers = temporal._windows_cover_behavior(trials, t, x, windows, base["clock_gate"]["min_scored_window_trials"])
    assay.require(covers == row["selected"]["behavior_coverage"],
                  f"Behavior/trial coverage differs from the archived admission for {row['subject']}")
    phases, panel = load_phases(row, ref, short, base, client, scratch, fs, knots)
    ids = sum(panel, [])
    counts = [assay.phase_counts(phase["times"], phase["clusters"], ids, phase["span"]) for phase in phases]
    combined = np.vstack((counts[1], counts[2]))
    fit_span, cal_span, eval_span = (list(map(int, span)) for span in windows)
    assay.require(fit_span[1] - fit_span[0] == cal_span[1] - cal_span[0] == eval_span[1] - eval_span[0] == 180
                  and fit_span[1] + 60 == cal_span[0] and cal_span[1] == eval_span[0],
                  "Frozen phase geometry changed")
    stream = {"wheel_t": t, "wheel_x": x, "trials": trials}
    fit_stream = assay.clip_stream(stream, fit_span[0], fit_span[1])
    support_stream = assay.clip_stream(stream, cal_span[0], eval_span[1])
    fit_origins = fit_span[0] + np.arange(39, 151, dtype=np.float64)
    eval_origins = eval_span[0] + np.arange(0, 151, dtype=np.float64)
    # Missing wheel windows are not evidence of a stationary wheel. A singleton
    # still has the protocol-defined zero value; an empty window excludes the row.
    def supported(phase, origins):
        _, counts = assay.wheel_features(phase["wheel_t"], phase["wheel_x"], origins)
        return (counts > 0).all(axis=1)

    fit_ok = supported(fit_stream, fit_origins)
    eval_ok = supported(support_stream, eval_origins)
    fit_bins = np.arange(39, 151)[fit_ok]
    current = 180 + np.arange(151)[eval_ok]
    eval_bins = {"current": current, "shifted": current - assay.SHIFT_S}
    horizons_out = {}
    for horizon in horizons:
        result = assay.evaluate_horizon(fit_stream, support_stream, fit_stream["trials"],
                                        support_stream["trials"], fit_origins[fit_ok], eval_origins[eval_ok], horizon,
                                        counts_fit=counts[0], counts_eval=combined,
                                        fit_bins=fit_bins, eval_bins=eval_bins)
        reference = local_result["animals"][[a["subject"] for a in local_result["animals"]].index(row["subject"])]
        archived_behavior = reference["horizons"][str(horizon)]["scores"]["behavior_only"]["mse"]
        pilot = assay.evaluate_horizon(fit_stream, support_stream, fit_stream["trials"],
                                       support_stream["trials"], fit_origins, eval_origins, horizon)
        observed_behavior = pilot["scores"]["behavior_only"]["mse"]
        result["diagnostics"]["empty_feature_windows_dropped"] = {
            "fit": int((~fit_ok).sum()), "eval": int((~eval_ok).sum())}
        assay.require(abs(observed_behavior - archived_behavior) <= 1e-12 * max(1.0, abs(archived_behavior)),
                      f"Behavior-only MSE changed between the local and neural runs for {row['subject']}/{horizon}")
        result["fit_target_sha256"] = hashlib.sha256(
            np.ascontiguousarray(np.asarray(result.pop("fit_targets"))).tobytes()).hexdigest()
        result["eval_target_sha256"] = hashlib.sha256(
            np.ascontiguousarray(np.asarray(result.pop("eval_targets"))).tobytes()).hexdigest()
        horizons_out[str(horizon)] = result
    return {"subject": row["subject"], "eid": row["eid"], "pid": row["pid"], "lab": row["lab"],
            "engineering_pass": True, "sidecars": receipts,
            "bpod": {"observed": observed, "archived": ref["bpod"]},
            "panel": panel, "panel_support": ref["fit_support"],
            "ap_archived": ref["ap"],
            "counts": {"fit": [int(v) for v in counts[0].sum(axis=0)],
                       "calibration": [int(v) for v in counts[1].sum(axis=0)],
                       "evaluation": [int(v) for v in counts[2].sum(axis=0)]},
            "horizons": horizons_out}


def pooled(animals: list[dict], horizons) -> dict:
    out = {}
    for horizon in horizons:
        key = str(horizon)
        arms = ("behavior_only", "behavior_plus_neural", "behavior_plus_past_shift",
                "fit_target_mean", "persistence")
        mse = {arm: [a["horizons"][key]["scores"][arm]["mse"] for a in animals] for arm in arms}
        means = {arm: float(np.mean(value)) for arm, value in mse.items()}
        out[key] = {
            "horizon_ms": int(horizon), "n_mice": len(animals),
            "equal_mouse_mean_mse": means,
            "paired_neural_vs_behavior": assay.paired_stats(mse["behavior_only"], mse["behavior_plus_neural"]),
            "paired_neural_vs_shift": assay.paired_stats(mse["behavior_plus_past_shift"], mse["behavior_plus_neural"]),
            "paired_shift_vs_behavior": assay.paired_stats(mse["behavior_only"], mse["behavior_plus_past_shift"]),
            "per_mouse_mse": {arm: {a["subject"]: mse[arm][i] for i, a in enumerate(animals)} for arm in arms},
        }
    return out


def verdict(animals: list[dict], pooled_rows: dict, cfg: dict) -> dict:
    key = str(cfg["assay"]["primary_horizon_ms"])
    primary = pooled_rows[key]
    gates = cfg["decision"]
    complete = bool(len(animals) == len(cfg["cohort_order"]) == gates["required_mice"]
                    and all(a["engineering_pass"] for a in animals))
    positive = sum(1 for a in animals
                   if a["horizons"][key]["diagnostics"]["correction_penalty"] is not None)
    floor = gates["support_floor"]
    insufficient = []
    for animal in animals:
        d = animal["horizons"][key]["diagnostics"]
        if (d["fit_rows"] < floor["paired_fit_origins"]
                or d["eval_rows"] < floor["paired_evaluation_origins"] or not d["task_events"]):
            insufficient.append(animal["subject"])
    support_ok = not insufficient
    if not complete or not support_ok:
        return {"status": "engineering_incomplete" if not complete else "support_insufficient",
                "engineering_complete": complete, "support_ok": support_ok,
                "support_insufficient": insufficient, "primary_neural_supported": None,
                "policy": "Descriptive only; no six-mouse effect gate on incomplete paired support.",
                "scored": False, "promotion": "none"}
    gate = assay.primary_gate(
        [primary["per_mouse_mse"]["behavior_only"][a["subject"]] for a in animals],
        [primary["per_mouse_mse"]["behavior_plus_neural"][a["subject"]] for a in animals],
        [primary["per_mouse_mse"]["behavior_plus_past_shift"][a["subject"]] for a in animals],
        positive, required_mice=gates["required_mice"], required_wins=gates["required_wins"],
        min_relative_gain=gates["min_equal_mouse_relative_gain"],
        max_mean_guard_loss=gates["max_equal_mouse_mean_guard_loss"],
        max_single_guard_loss=gates["max_single_mouse_guard_loss"])
    status = gate["status"]
    dmice = [a["horizons"][key]["diagnostics"]["d_neural"] for a in animals]
    return {
        "engineering_complete": complete,
        "positive_neural_correction_mice": int(positive),
        "primary_5s": {"mean_mse": gate["mean_mse"],
                       "neural_vs_behavior": gate["neural_vs_behavior"],
                       "neural_vs_shift": gate["neural_vs_shift"],
                       "shift_vs_behavior": primary["paired_shift_vs_behavior"],
                       "guard_pass": gate["guard_pass"],
                       "supports": gate["supports"]},
        "status": status,
        "support_ok": support_ok,
        "primary_neural_supported": bool(gate["supports"]),
        "d_neural": {"per_mouse": dmice,
                     "identified_mice": int(sum(1 for value in dmice if value["identified"]))},
        "scored": False, "promotion": "none",
        "policy": {"primary_horizon_ms": cfg["assay"]["primary_horizon_ms"],
                   "other_horizons": "descriptive only",
                   "claim": "available-clock predictive information beyond matched behavior history, not an intervention effect"},
    }


def admission_payload(cfg, files, cache: Path | None) -> dict:
    status = range_status(files, cache)
    return {
        "schema": "magi_hg.pi3_ibl.neural.admission.v1",
        "protocol": PROTOCOL,
        "manifest": {key: files[key] for key in ("bytes",)},
        "per_subject_ranges": files["per_subject"],
        "unique_ranges": files["unique"],
        "local_range_cache": status,
        "expected_file_name": "lowercase SHA-256 of the exact range body, no extension",
        "command": "python -m experiments.magi_hg_round.pi3_ibl_neural --enable-frozen-ranges --range-cache DIR",
        "status": "ready" if status["missing"] == 0 else "blocked_missing_local_verified_ranges",
        "network_gets": 0,
        "spike_bytes_read": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--range-cache", type=Path, default=None)
    parser.add_argument("--sidecar-cache", type=Path, default=Path(os.path.expanduser(SIDECAR_ROOT)))
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--enable-frozen-ranges", action="store_true")
    args = parser.parse_args()

    cfg = contract.pinned_json(PROTOCOL)
    base = contract.pinned_json(M0)
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import pyarrow
        runtime["pyarrow"] = pyarrow.__version__
    except ImportError:
        runtime["pyarrow"] = None
    locked = cfg["runtime"]["neural"]
    if not args.audit_only:
        assay.require(args.enable_frozen_ranges and args.range_cache is not None,
                      "The neural run is opt-in: pass --enable-frozen-ranges and --range-cache DIR")
        assay.require(runtime["python"] == locked["python"] and runtime["numpy"] == locked["numpy"]
                      and runtime["pyarrow"] == locked["pyarrow"],
                      f"Run under: uv run --offline --no-project --python {locked['python']} "
                      f"--with numpy=={locked['numpy']} --with pyarrow=={locked['pyarrow']} python -m "
                      "experiments.magi_hg_round.pi3_ibl_neural --enable-frozen-ranges --range-cache DIR")
    split = contract.pinned_json(cfg["scope"]["parents"]["short_split"])
    causal = contract.pinned_json(cfg["scope"]["parents"]["causal_result"])
    short = contract.pinned_json(cfg["scope"]["parents"]["short_protocol"])
    cohort = cfg["cohort_order"]
    assay.require(split["subjects"] == cohort and split["event_rows_opened"] == 0,
                  "The archived split does not reconcile with the PI3 cohort")
    files = manifest(causal, cohort)
    cache = args.range_cache

    if args.audit_only:
        out = contract.ROOT / cfg["artifacts"]["neural_admission"]
        assay.require(not out.exists() and not out.is_symlink(), "The neural admission artifact cannot be overwritten")
        payload = admission_payload(cfg, files, cache)
        out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[PI3 neural audit] status={payload['status']} missing={payload['local_range_cache']['missing']} ({out.name})")
        return

    sidecars_root = Path(args.sidecar_cache)
    assay.require(sidecars_root.is_dir() and not sidecars_root.is_symlink(), "The pinned sidecar cache is missing")
    out = contract.ROOT / cfg["artifacts"]["neural_result"]
    assay.require(not out.exists() and not out.is_symlink(), "The neural result artifact cannot be overwritten")
    local_pin = {"path": cfg["artifacts"]["local_result"],
                 "sha256": "9f3beb485503c0aff4449a7a9c7179b87d5f4b9fcc8dac68ffe3774018bebd0c"}
    local_result = contract.pinned_json(local_pin)
    assay.require(local_result["protocol"] == PROTOCOL and local_result["verdict"]["behavior_stage"].startswith("complete"),
                  "The local behavior stage is missing or was produced by another protocol")
    client = LocalRanges(cache, base["sources"]["bucket"], files["receipts"], files["bytes"])
    selected = [row for row in split["screened"] if row["disposition"] == "eligible"]
    assay.require([row["subject"] for row in selected] == cohort, "The eligible split roster changed")
    # M3 causal receipts supply the extents; the short replication owns fit_support.
    short_result = contract.pinned_json(cfg["scope"]["parents"]["short_result"])
    refs = {a["subject"]: a for a in short_result["animals"]}
    for a in causal["animals"]:
        ref = refs[a["subject"]]
        assay.require(all(a[field] == ref[field] for field in ("panel", "ap", "bpod", "eid", "pid"))
                      and a["transport"]["ranges"] == ref["transport"]["ranges"],
                      "Causal and short replication sources do not agree")
    with TemporaryDirectory(prefix="magi-pi3-neural-") as scratch:
        animals = []
        for row in selected:
            ref = refs[row["subject"]]
            assay.require(ref["windows_s_half_open"] == row["selected"]["windows_s_half_open"]
                          and ref["eid"] == row["eid"] and ref["pid"] == row["pid"],
                          f"Archived session identity changed for {row['subject']}")
            animals.append(run_mouse(row, ref, short, base, client, scratch, local_result,
                                     cfg["assay"]["horizons_ms"], sidecars_root))
    assay.require(client.request_count == RANGE_COUNT and client.bytes_received == RANGE_BYTES,
                  "The scoring stage did not consume the exact range plan")
    pooled_rows = pooled(animals, cfg["assay"]["horizons_ms"])
    gate = verdict(animals, pooled_rows, cfg)
    result = {
        "schema": "magi_hg.pi3_ibl.neural.result.v1",
        "protocol": PROTOCOL,
        "sources": cfg["scope"]["parents"],
        "local_result": local_pin,
        "runner_sha256": {rel: _sha_file(contract.ROOT / rel) for rel in
                          ("experiments/magi_hg_round/pi3_ibl_assay.py",
                           "experiments/magi_hg_round/pi3_ibl_neural.py")},
        "runtime": runtime,
        "cohort_order": cohort,
        "animals": animals,
        "pooled": pooled_rows,
        "transport": {"network_gets": 0, "local_range_opens": client.request_count,
                      "local_range_bytes": client.bytes_received,
                      "unique_files": len(client.unique)},
        "verdict": gate,
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PI3 neural] status={gate['status']} primary_supported={gate['primary_neural_supported']} ({out.name})")


if __name__ == "__main__":
    main()
