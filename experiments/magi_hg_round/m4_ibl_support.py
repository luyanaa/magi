"""Execute the sealed M4 nested-support and transition contrasts on six IBL mice."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean, median
import time
from urllib.error import URLError

import numpy as np
import scipy
from pyarrow import ArrowInvalid

from . import launch_contract as contract
from . import m3_ibl_launch_intake as legacy_intake
from . import m4_ibl_support_assay as assay
from . import m4_ibl_support_intake as intake
from .m0_ibl_sources import IntakeError

PROTOCOL = {
    "path": "results/magi_hg/m4_ibl_support_v1_protocol.json",
    "sha256": "c3ac2f518d21d8b64f4c5bf8647c09f71844f56c5d6176f43903d42151ef7384",
    "commit": "87dc3e6e6da39b71cb7ce25010b8ffdcb13dc42f",
}


def _need(condition, message):
    if not condition:
        raise IntakeError(message)


def _runtime(cfg):
    pinned = cfg["runtime"]
    actual = {name: version(name) for name in ("numpy", "scipy", "pyarrow")}
    backends = {name: mod.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
                for name, mod in (("numpy", np), ("scipy", scipy))}
    _need(all(actual[k] == pinned[k] for k in actual)
          and all(value == pinned["linear_algebra_backend"] for value in backends.values()),
          "M4 support requires the pinned OpenBLAS runtime")
    return {**actual, "python": platform.python_version(), "blas": backends}


def _compare(animals, reference, contender):
    ratios, errors = {}, {}
    for animal in animals:
        base, alt = reference(animal), contender(animal)
        _need(np.isfinite(base) and np.isfinite(alt) and base > 0 and alt >= 0,
              "Paired MSE or its relative denominator is invalid")
        ratios[animal["subject"]] = alt / base
        errors[animal["subject"]] = alt
    gains = {subject: 1.0 - ratio for subject, ratio in ratios.items()}
    return {"equal_mouse_relative_gain": mean(gains.values()), "strict_wins": sum(g > 0 for g in gains.values()),
            "median_mse_ratio": median(ratios.values()), "mean_mse_hz2": mean(errors.values()),
            "per_mouse_relative_gain": gains}


def _crossings(curve):
    points = [(int(h), row["equal_mouse_relative_gain"]) for h, row in curve.items()]
    brackets = []
    for (lo, a), (hi, b) in zip(points, points[1:]):
        if a > 0 > b:
            brackets.append({"lo_ms": lo, "hi_ms": hi,
                             "linear_ms": lo + (hi - lo) * a / (a - b) if lo >= 1000 else None})
    return {"exact_zero_knots_ms": [h for h, y in points if y == 0],
            "positive_to_negative_brackets": brackets}


def _summarize(cfg, animals):
    _need([animal["subject"] for animal in animals] == cfg["cohort"], "Require the entire paired M4 roster")
    support = {}
    scfg = cfg["support_2a"]
    baseline = str(scfg["decision"]["compare_dimension"])
    for length in map(str, cfg["split"]["training_lengths_s"]):
        support[length] = dims = {}
        for dim in map(str, scfg["dimensions"]):
            dims[dim] = {penalty: {
                h: _compare(animals, lambda a: a["support"][length][baseline][penalty][h],
                            lambda a: a["support"][length][dim][penalty][h])
                for h in map(str, scfg["horizons_ms"])} for penalty in scfg["regularizers"]}
    gate = scfg["decision"]
    primary = support[str(gate["training_length_s"])]
    eligible = {}
    for dim in map(str, gate["candidate_dimensions"]):
        row = primary[dim][gate["primary_regularizer"]][str(gate["primary_horizon_ms"])]
        eligible[dim] = (row["strict_wins"] >= gate["minimum_strict_wins"]
                         and row["equal_mouse_relative_gain"] >= gate["minimum_equal_mouse_relative_gain"])
    tcfg = cfg["transition_2b"]
    transition = {}
    for condition in tcfg["conditions"]:
        curve = {h: _compare(animals, lambda a: a["transition"][condition][h]["mse_1s_hz2"],
                             lambda a: a["transition"][condition][h]["mse_250ms_hz2"])
                 for h in map(str, tcfg["horizons_ms"])}
        transition[condition] = {"by_horizon_ms": curve, **_crossings(curve)}
    return {"support_by_length_s": support, "support_gate_by_dimension": eligible,
            "transition_by_condition": transition}


def _old_parity(cfg, scored, archived):
    tcfg = cfg["transition_2b"]
    old = archived["new"]["factorial_arms"]
    differences = []
    for h in map(str, tcfg["old_parity_horizons_ms"]):
        actual = scored["transition"]["old_180"][h]
        for width, name in ((1000, "mse_1s_hz2"), (250, "mse_250ms_hz2")):
            expected = old[f"d2-bin{width}ms-C0"][h]
            _need(expected["n_origins"] == 151, "Archived target grid has changed")
            differences.append(abs(actual[name] - expected["matched_mse_hz2"]))
    worst = max(differences)
    _need(worst <= tcfg["old_parity_abs_mse_tol_hz2"],
          f"Old M3 d=2 parity failed for {archived['subject']}: {worst:.12g} Hz²")
    return {"paired_scores": len(differences), "max_abs_delta_hz2": worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibl-cache", type=Path, default=Path.home() / "Library/Caches/magi-hg")
    args = parser.parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    archive = contract.pinned_json(cfg["sources"]["m3_abc_results"])
    parent = contract.pinned_json(cfg["sources"]["m3_abc_protocol"])
    _need(archive["protocol"]["sha256"] == cfg["sources"]["m3_abc_protocol"]["sha256"]
          and archive["engineering_complete"] is True and parent["cohort"] == cfg["cohort"],
          "Archived M3 cohort or protocol differs from the M4 lock")
    legacy_intake._check_code(archive["code_sha256"], "M3 ABC", {})
    originals = {row["subject"]: row for row in archive["animals"]}
    _need(list(originals) == cfg["cohort"], "M3 archive roster is not the complete frozen cohort")
    out = contract.ROOT / cfg["artifacts"]["result"]
    _need(not out.exists() and not out.is_symlink(), f"Refusing overwrite: {out}")
    runtime = _runtime(cfg)
    started_at, start = datetime.now(timezone.utc).isoformat(), time.monotonic()
    rows, failure = [], None
    for_subject = None
    try:
        for idx, data in enumerate(intake.iter_mice(cfg, args.ibl_cache)):
            for_subject = data["subject"]
            _need(idx < len(originals) and for_subject == cfg["cohort"][idx], "Unexpected IBL cohort ordering")
            archived = originals[for_subject]
            _need(data["old_windows"] == archived["windows_s_half_open"]
                  and data["panel_cluster_ids_by_region"] == archived["panel_cluster_ids_by_region"],
                  f"Archived M3 windows or panel changed for {for_subject}")
            scored = assay.score_panel(data["old_counts"], data["right_counts"], cfg)
            rows.append({**{k: data[k] for k in ("subject", "panel_cluster_ids_by_region", "old_windows",
                                                "right_windows", "acquisition")},
                         "old_anchor_parity": _old_parity(cfg, scored, archived), **scored})
            print(f"[M4-Support {for_subject}] right stop={data['right_windows'][0][1]} s; old parity passed", flush=True)
            for_subject = None
        summary = _summarize(cfg, rows)
    except (IntakeError, ArrowInvalid, URLError, OSError) as exc:
        failure = {"subject": for_subject, "kind": type(exc).__name__, "issue": str(exc)}
        summary = None
    code_files = (Path(__file__).resolve(), Path(assay.__file__).resolve(), Path(intake.__file__).resolve())
    report = {"schema": "magi_hg.m4_ibl.support.result.v1", "protocol": PROTOCOL,
              "started_at_utc": started_at, "elapsed_s": round(time.monotonic()-start, 2),
              "runtime": runtime, "parents": cfg["sources"],
              "code_sha256": {str(p.relative_to(contract.ROOT)): sha256(p.read_bytes()).hexdigest() for p in code_files},
              "engineering_complete": failure is None, "failure": failure, "animals": rows,
              "summary": summary, "promotion": "none"}
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with out.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    if failure is not None:
        print(f"[M4-Support] engineering failure: {failure}", flush=True)
    print(f"[M4-Support] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
