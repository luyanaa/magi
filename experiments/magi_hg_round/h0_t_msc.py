"""Stage-gated native MSC within-run holdout, with no cross-day inference."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean
from tempfile import TemporaryDirectory
import time

import numpy as np
import scipy
import SimpleITK as sitk

from . import h0_hcptrt_feasibility as transport
from . import h0_hcptrt_projection as projection
from . import h0_hcptrt_raw_audit as raw_audit
from . import h0_hcptrt_raw_operator as operator
from . import h0_t_msc_assay as assay
from . import h0_t_msc_intake as intake
from . import launch_contract as contract
from ..zebrafish_v2_round import pg2_slow_fast_generation as pg2

PROTOCOL = {
    "path": "results/magi_hg/h0_t_msc_v1_protocol.json",
    "sha256": "969fc96dfc20c4e4c859ce924783a2c8bce68b3dc6b344cf4b5f94668e99e415",
    "commit": "61234548c43d019be90bf4e1171cadec1da9cac7",
}
_need = projection._need
PATH_METRICS = ("path_es", "amplitude", "spatial_cov", "temporal_cov", "acf")


def _runtime(cfg):
    versions = {name: version(name) for name in ("numpy", "scipy", "nibabel", "simpleitk")}
    blas = {name: lib.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
            for name, lib in (("numpy", np), ("scipy", scipy))}
    pinned = cfg["runtime"]
    _need(all(versions[name] == pinned[name] for name in versions)
          and all(name == pinned["linear_algebra_backend"] for name in blas.values()),
          "H0-T requires the pinned native-reader and OpenBLAS environment")
    return {**versions, "python": platform.python_version(), "blas": blas}


def _mean_metrics(rows, keys):
    return {key: mean(row[key] for row in rows) for key in keys}


def _summarize(scored, cfg):
    """One weight each per distinct subject; no window-level inferential pooling."""
    _need(len(scored) == cfg["sources"]["msc"]["required_subjects"], "The two-run summary requires both subjects")
    settings = cfg["stage1"]
    summary = {}
    for arm in settings["preprocessing"]:
        summary[arm] = models = {}
        for model in settings["models"]:
            paired = [run["arms"][arm]["models"][model] for run in scored]
            item = {"mean_mse_by_h_tr": _mean_metrics([r["mse_by_h_tr"] for r in paired],
                                                      map(str, settings["prediction_horizons_tr"])),
                    "mean_generation": _mean_metrics([r["generation"] for r in paired], PATH_METRICS)}
            if model.startswith("pca_ou_"):
                item["mean_obs_oracle"] = _mean_metrics([r["obs_oracle"] for r in paired], PATH_METRICS)
            models[model] = item
    return summary


def _execute(cfg, work):
    admitted, preflight, template = intake.admit(cfg, work)
    if not preflight["pass"]:
        return preflight, [], None, {"stage": "preflight", "issue": preflight.get("failure")}
    roster = [run["subject"] for run in admitted]
    candidates = cfg["sources"]["msc"]["candidate_order"]
    _need(template is not None and len(roster) == len(set(roster)) == cfg["sources"]["msc"]["required_subjects"]
          and roster == [subject for subject in candidates if subject in roster],
          "Stage 1 cannot begin without two distinct preflight-admitted runs")
    rows = []
    for idx, run in enumerate(admitted):
        try:
            values, readout = intake.extract_observations(run, template, cfg)
            scored = assay.score_run(values, cfg, idx)
        except transport.INPUT_ERRORS as exc:
            return preflight, rows, None, {"stage": "holdout", "subject": run["subject"], "issue": str(exc)}
        rows.append({"subject": run["subject"], "readout": readout, **scored})
        print(f"[H0-T {run['subject']}] scored {len(scored['origins'])} complete 20-TR origins", flush=True)
    return preflight, rows, _summarize(rows, cfg), None


def main():
    cfg = contract.pinned_json(PROTOCOL)
    contract.pinned_json(cfg["sources"]["raw_prefix"])
    contract.pinned_json(cfg["sources"]["pg2_metrics"])
    out = contract.ROOT / cfg["artifacts"]["result"]
    _need(not out.exists() and not out.is_symlink(), f"Refusing overwrite: {out}")
    runtime = _runtime(cfg)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    started_at, start = datetime.now(timezone.utc).isoformat(), time.monotonic()
    with TemporaryDirectory(prefix="magi-h0-t-") as work:
        try:
            preflight, runs, summary, failure = _execute(cfg, Path(work))
        except transport.INPUT_ERRORS as exc:
            preflight, runs, summary = None, [], None
            failure = {"stage": "source_or_admission", "kind": type(exc).__name__, "issue": str(exc)}
    paths = (Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in
             (assay, intake, operator, projection, raw_audit, transport, pg2)))
    report = {
        "schema": "magi_hg.h0_t.msc.result.v1", "protocol": PROTOCOL,
        "started_at_utc": started_at, "elapsed_s": round(time.monotonic() - start, 2),
        "runtime": runtime, "sources": cfg["sources"],
        "code_sha256": {str(p.relative_to(contract.ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths},
        "scope": "within_run_temporal_holdout_offline_only", "promotion": "none",
        "stage0": preflight, "stage1": {"runs": runs, "summary": summary},
        "engineering_complete": failure is None, "failure": failure,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with out.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    if failure is not None:
        print(f"[H0-T] stopped: {failure}", flush=True)
    print(f"[H0-T] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
