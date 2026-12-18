"""Reproduce v1 and execute the frozen M3-A/B/C contrasts on the same six IBL mice."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
import http.client
import json
from pathlib import Path
import ssl
from urllib.parse import urlsplit

import numpy as np

from . import launch_contract as contract
from . import m0_ibl_sources as src
from . import m3_ibl_abc_context as context
from . import m3_ibl_abc_neural as neural
from . import m3_ibl_launch as legacy
from . import m3_ibl_launch_intake as intake

PROTOCOL = {"path": "results/magi_hg/m3_ibl_abc_v2_protocol.json",
            "sha256": "21024c3ebf34aeadf0e143ebfe028e2e6cf797c65c3431e40b53942e343eedad",
            "commit": "1654ba01eab8de24b228fbffff165b477d596977"}
_need = legacy._require


def range_id(row):
    return row["url"], tuple(row["byte_range_half_open"])


class BoundRanges(src.PublicSources):
    """Only archive-observed, nonredirecting, version-matched IBL byte ranges."""
    def __init__(self, root, bucket, receipts, timeout):
        self.expected = {range_id(r): r for r in receipts}
        _need(len(self.expected) == len(receipts) and all(r.get("matches_prior_receipt") for r in receipts),
              "Expected distinct verified v1 source ranges")
        self.requested = set()
        self.attempts = []
        super().__init__(root, bucket, {"max_http_gets": len(receipts) + min(len(receipts), 6),
                                       "max_total_bytes": sum(r["bytes"] for r in receipts),
                                       "http_timeout_s": timeout})

    @contextmanager
    def _open(self, request):
        headers = {k.lower(): v for k, v in request.header_items()}
        range_value = headers.get("range", "")
        low, sep, high = range_value.removeprefix("bytes=").partition("-")
        _need(range_value.startswith("bytes=") and sep and low.isdigit() and high.isdigit(),
              "Missing or malformed IBL byte-range header")
        key = request.full_url, (int(low), int(high) + 1)
        expected = self.expected.get(key)
        _need(expected is not None and request.get_method() == "GET" and key not in self.requested
              and headers.get("if-match") == expected["listed_etag"] and headers.get("accept-encoding") == "identity",
              "Unregistered, duplicate, or unversioned IBL byte request")
        self.requested.add(key)
        url = urlsplit(key[0])
        source = urlsplit(self.bucket)
        _need(url.scheme == "https" and url.netloc == source.netloc and not url.query
              and not url.fragment and url.path.endswith(".pqt"), "Unapproved IBL range endpoint")
        for attempt in (1, 2):
            _need(self.request_count < self.budget["max_http_gets"], "IBL source retry budget exhausted")
            conn = http.client.HTTPSConnection(url.hostname, timeout=self.budget["http_timeout_s"])
            self.request_count += 1
            row = {"range": list(key[1]), "purpose": expected["purpose"], "attempt": attempt, "status": None}
            self.attempts.append(row)
            try:
                conn.request("GET", url.path, headers=headers)
                response = conn.getresponse()
            except (ssl.SSLEOFError, ConnectionResetError, TimeoutError) as exc:
                conn.close()
                row["transport_error"] = type(exc).__name__
                if attempt == 1:
                    continue  # No response body has reached the parser; replay the exact request once.
                raise
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                row["transport_error"] = type(exc).__name__
                raise src.IntakeError("No verified IBL response headers") from exc
            try:
                with response:
                    row["status"] = response.status
                    _need(response.status == 206 and response.headers.get("Content-Length") == str(expected["bytes"])
                          and response.headers.get("ETag") == expected["listed_etag"]
                          and response.headers.get("Content-Encoding", "identity") == "identity"
                          and response.headers.get("Content-Range") == f'bytes {low}-{high}/{expected["object_bytes"]}',
                          "IBL response did not preserve the locked byte range and ETag")
                    response.geturl = lambda: key[0]  # The direct HTTPS connection never follows redirects.
                    yield response
                return
            finally:
                conn.close()

    def _read(self, stream, max_size):
        try:
            yield from super()._read(stream, max_size)
        except http.client.IncompleteRead as exc:
            self.bytes_received += len(exc.partial)
            raise src.IntakeError("Incomplete body of a pinned IBL range") from exc
        except http.client.HTTPException as exc:
            raise src.IntakeError("Could not read the pinned IBL range body") from exc

    def assert_complete(self):
        observed = {range_id(r): r for r in self.ledger}
        _need(observed.keys() == self.expected.keys() == self.requested and len(self.ledger) == len(observed),
              "Actual projection did not use the whole frozen, and only frozen, range roster")
        for key, r in observed.items():
            want = self.expected[key]
            _need(r.get("matches_prior_receipt") and all(r[k] == want[k] for k in (
                "sha256", "bytes", "listed_etag", "object_bytes", "purpose", "row_group")),
                "Replayed byte receipt differs from the successful v1 acquisition")


def frozen_references(protocol):
    original = contract.pinned_json(protocol["sources"]["v1"])
    repair = contract.pinned_json(protocol["sources"]["v1_csh_continuation"])
    _need(original["protocol_sha256"] == repair["protocol_sha256"] == protocol["sources"]["launch"]["sha256"]
          and repair["parent_result"]["sha256"] == protocol["sources"]["v1"]["sha256"]
          and repair["runner_sha256"] == original["runner_sha256"], "The old scorer or the CSH bridge is unbound")
    refs = {a["subject"]: a for a in original["animals"]}
    csh = repair["animal"]
    _need(csh["subject"] == "CSH_ZAD_019" and not refs[csh["subject"]]["engineering_pass"]
          and csh["engineering_pass"], "The CSH continuation cannot replace an accepted legacy result")
    refs[csh["subject"]] = csh
    _need(list(refs) == protocol["cohort"] and all(x["engineering_pass"] for x in refs.values()),
          "Missing original or continuation results for the frozen roster")
    code = {}
    intake._check_code(original["runner_sha256"], "v1 reproduction", code)
    return refs, code


def legacy_parity(replay, archived):
    _need(replay["origin_rule"] == archived["origin_rule"] and replay["bin_conservation"] == archived["bin_conservation"],
          "Legacy replay lost its physical target grid or bin witness")
    witness, maximum = 0, 0.0
    for group in ("arms", "placebos", "behavior_only"):
        left, right = replay[group], archived[group]
        if group == "behavior_only":
            left, right = [left], [right]
        _need(len(left) == len(right), "Legacy arm count changed")
        for got, want in zip(left, right, strict=True):
            _need(got.get("label") == want.get("label") and got["horizons"].keys() == want["horizons"].keys(),
                  "Legacy matched arm or horizon grid changed")
            for horizon, measure in got["horizons"].items():
                expected = want["horizons"][horizon]
                _need(measure["n_origins"] == expected["n_origins"], "A legacy paired origin was dropped")
                maximum = max(maximum, abs(measure["matched_mse_hz2"] - expected["matched_mse_hz2"]))
                witness += 1
    _need(witness == 100 and maximum <= 1e-8, "Legacy paired MSE reproduction did not meet the fixed tolerance")
    return {"matched_scores": witness, "maximum_abs_mse_delta_hz2": maximum,
            "origin_target_sha256": replay["origin_rule"]["origin_target_sha256"]}


def measures(prediction, truth, ms):
    _need(prediction.shape == truth.shape and prediction.shape[1:] == (len(ms), 2),
          "A prediction differs from the registered physical targets")
    return {str(h): legacy._score(prediction[:, j], truth[:, j]) for j, h in enumerate(ms)}


def paired_strata(predictions, truth, ctx_eval, horizons):
    scopes = {f"task_{name}": ctx_eval.phase == name for name in ("no_event", "start", "stim_on", "feedback")}
    scopes.update(moving=ctx_eval.moving, still=~ctx_eval.moving)
    return {key: {"origins": int(mask.sum()), "scores": None if mask.sum() < 10 else
                   {name: measures(val[mask], truth[mask], horizons) for name, val in predictions.items()}}
            for key, mask in scopes.items()}


def evaluate(spec, admitted, settings):
    data = neural.prepare(spec, admitted, settings)
    behavior = admitted["behavior"]
    fit_ctx = context.make_context(behavior, data.fit_origins_s, spec["windows"][0][0])
    eval_ctx = context.make_context(behavior, data.eval_origins_s, spec["windows"][1][0])
    prefix = {"neural": neural.audit_prefix(data),
              "behavior": context.audit_prefix(behavior, data.eval_origins_s, spec["windows"][1][0])}
    _need(all(a["pass"] for a in prefix.values()), "Real input-prefix checks failed")
    _need(all(p["earlier_wheel"]["status"] == "detected" for p in prefix["behavior"]["checks"]),
          "No earlier wheel delivery detected at one of the registered real cuts")
    hypotheses = settings["interventions"]
    controls = {"behavior_only": measures(context.behavior_only(fit_ctx, eval_ctx, data.targets_fit),
                                           data.targets_eval, data.horizons_ms)}
    arms, extra = {}, {}
    strata = joint = None
    for b in hypotheses["bin_ms"]:
        for d in hypotheses["dimensions"]:
            fit, evals = neural.neural_predictions(data, b, d)
            global_columns = (data.global_fit, data.global_eval) if [b, d] in hypotheses["global_context_diagnostics"] else (None, None)
            corrections = context.context_predictions(fit_ctx, eval_ctx, data.targets_fit - fit, *global_columns)
            preds = {"C0": evals, **{name: evals + offsets for name, offsets in corrections.items()}}
            label = lambda name: legacy._arm_label(d, b, name)
            for name, p in preds.items():
                dest = arms if name in hypotheses["contexts"] else extra
                dest[label(name)] = measures(p, data.targets_eval, data.horizons_ms)
            if (b, d) == (1000, 2):
                strata = paired_strata({k: preds[k] for k in hypotheses["contexts"]}, data.targets_eval,
                                       eval_ctx, data.horizons_ms)
                joint = context.joint_diagnostic(fit_ctx, eval_ctx, behavior, data.horizons_ms,
                                                 data.fit_origins_s, data.eval_origins_s,
                                                 data.targets_fit, data.targets_eval, fit, evals)
    _need(len(arms) == 45 and len(extra) == 32 and strata is not None and joint is not None,
          "Missing a locked factorial cell or control")
    return {"factorial_arms": arms, "additional_arms": extra, "controls": controls, "anchor_strata": strata,
            "anchor_joint_outputs": joint, "conservation": data.conservation, "basis": data.basis_audit,
            "wheel_feature_coverage": {name: int(np.count_nonzero(ctx.wheel_samples >= 2))
                                       for name, ctx in (("fit", fit_ctx), ("evaluation", eval_ctx))},
            "prefix": prefix, "origins": {"fit": len(data.fit_origins_s), "evaluation": len(data.eval_origins_s),
                                           "physical_target_ms": list(data.horizons_ms)}}


def contrast_summary(rows, protocol):
    complete = len(rows) == len(protocol["cohort"]) and all(a["engineering_pass"] for a in rows)
    summaries = {}
    for name, c in protocol["primaries"].items():
        if name == "decision":
            continue
        label = lambda x: legacy._arm_label(x[1], x[0], x[2])
        ref, new, h = label(c["reference"]), label(c["comparison"]), str(c["horizon_ms"])
        per_mouse = []
        contrasts = {k: [] for k in c.get("must_also_beat_at_equal_mouse_mean_mse", [])}
        for animal in rows:
            if not animal["engineering_pass"]:
                continue
            mat = animal["new"]
            a, b = (mat["factorial_arms"][arm][h]["matched_mse_hz2"] for arm in (ref, new))
            per_mouse.append({"subject": animal["subject"], "reference_mse_hz2": a, "new_mse_hz2": b,
                              "relative_improvement": (a - b) / a if a > 0 else None, "win": b < a})
            for control, values in contrasts.items():
                matches = (mat["controls"][control] if control == "behavior_only" else
                           mat["additional_arms"][legacy._arm_label(c["comparison"][1], c["comparison"][0], control)])
                values.append(matches[h]["matched_mse_hz2"] - b)
        diffs = [r["relative_improvement"] for r in per_mouse]
        valid = [d for d in diffs if d is not None]
        mean = float(np.mean(valid)) if valid and len(valid) == len(diffs) else None
        wins = sum(r["win"] for r in per_mouse)
        controls = {k: float(np.mean(values)) if values else None for k, values in contrasts.items()}
        summaries[name] = {"reference": ref, "comparison": new, "horizon_ms": int(h), "per_mouse": per_mouse,
                           "paired_wins": wins, "equal_mouse_mean_relative_improvement": mean,
                           "control_minus_comparison_mean_mse_hz2": controls,
                           "development_support": bool(complete and wins >= 5 and mean is not None and mean >= .02
                                                       and all(d is not None and d > 0 for d in controls.values()))}
    return summaries


def one_mouse(spec, reference, materials, protocol):
    bucket, bounds = materials["m0_protocol"]["sources"]["bucket"], protocol["transport"]
    cache = materials[f'{spec["cache"]}_cache']
    _need(spec["windows"] == reference["windows_s_half_open"] and spec["identity"] == reference["identity"]
          and spec["panel"] == reference["panel_cluster_ids_by_region"], "Exact v1 panel, split or insertion changed")
    transport = BoundRanges(cache, bucket, reference["transport"]["ranges"], bounds["socket_timeout_s"])
    offline = src.PublicSources(cache, bucket, {"max_http_gets": 0, "max_total_bytes": 0,
                                                 "http_timeout_s": bounds["socket_timeout_s"]})
    from pyarrow import ArrowInvalid
    admitted = intake.admit(spec, materials, transport, {spec["cache"]: offline})
    result = {"subject": spec["subject"], "windows_s_half_open": spec["windows"], "panel_cluster_ids_by_region": spec["panel"],
              "engineering_pass": False, "transport": {"GETs": transport.request_count, "bytes": transport.bytes_received,
                "attempts": transport.attempts, "verified_ranges": transport.ledger, "offline_GETs": offline.request_count}}
    if not admitted["ok"]:
        result.update(stage="archive_bound_intake", issue=admitted["issue"])
        return result
    try:
        transport.assert_complete()
        result["acquisition"] = intake.summarize(spec, admitted)
        # The v2 arm scorer receives original signals only; the archive is a parity witness, not input.
        result["v1_reproduction"] = legacy_parity(legacy._evaluate_animal(spec, admitted, materials["protocol"]), reference)
        result["new"] = evaluate(spec, admitted, protocol)
        result["engineering_pass"] = True
    except (src.IntakeError, ArrowInvalid, np.linalg.LinAlgError) as exc:
        result.update(stage="v1_parity_or_v2_assay", issue=str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cache = Path.home() / "Library/Caches/magi-hg"
    parser.add_argument("--m0-cache", type=Path, default=cache / "ibl-m0-v1")
    parser.add_argument("--v3-cache", type=Path, default=cache / "ibl-m2-loao-v3")
    args = parser.parse_args()
    protocol = contract.pinned_json(PROTOCOL)
    output = contract.ROOT / protocol["artifacts"]["result"]
    _need(not output.exists() and not output.is_symlink(), "M3 A/B/C results are immutable")
    started = datetime.now(timezone.utc).isoformat()
    refs, pins = frozen_references(protocol)
    material = intake._load_materials(args.m0_cache, args.v3_cache)
    specs = intake.build_specs(material)
    _need([s["subject"] for s in specs] == protocol["cohort"], "Intake changed the frozen order")
    sizes = [len(a["transport"]["ranges"]) for a in refs.values()]
    bounds = protocol["transport"]
    _need(sum(n + min(n, 6) for n in sizes) <= bounds["max_remote_gets"] and
          sum(r["bytes"] for a in refs.values() for r in a["transport"]["ranges"]) <= bounds["max_remote_bytes"],
          "The six source projections or retry budgets exceed the global bounds")
    animals = {}
    with ThreadPoolExecutor(max_workers=3) as work:
        pending = [work.submit(one_mouse, s, refs[s["subject"]], material, protocol) for s in specs]
        for job in as_completed(pending):
            row = job.result()
            animals[row["subject"]] = row
            print(f'[M3 ABC] {row["subject"]}: {"PASS" if row["engineering_pass"] else row["stage"]}', flush=True)
    rows = [animals[s] for s in protocol["cohort"]]
    totals = {k: sum(r["transport"][k] for r in rows) for k in ("GETs", "bytes", "offline_GETs")}
    _need(totals["GETs"] <= bounds["max_remote_gets"] and totals["bytes"] <= bounds["max_remote_bytes"]
          and not totals["offline_GETs"], "Total M3 A/B/C I/O exceeds fixed public-only scope")
    complete = all(a["engineering_pass"] for a in rows)
    code = {str(path.relative_to(contract.ROOT)): intake._sha_file(path) for path in (
        Path(__file__).resolve(), Path(neural.__file__).resolve(), Path(context.__file__).resolve())}
    payload = {"schema": "magi_hg.m3_ibl.abc.results.v2", "protocol": PROTOCOL, "started_at_utc": started,
               "sources": protocol["sources"], "versions": {p: version(p) for p in ("numpy", "pyarrow")},
               "code_sha256": {**code, **pins}, "engineering_complete": complete, "animals": rows,
               "transport": totals, "primaries": contrast_summary(rows, protocol), "promotion": "none"}
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f'[M3 ABC] {sum(a["engineering_pass"] for a in rows)}/6; wrote {output.relative_to(contract.ROOT)}', flush=True)
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
