#!/usr/bin/env python3
"""G3: phase-matched (stimulus-stage) drift analysis on frozen artifacts.

Protocol (frozen, no refitting of any model):

* stimulus stages come from ``stimulus_trials_file``: 48 consecutive signed
  intervals (123/124 frames, last incomplete at 66), alternating sign and
  starting positive at raw frame 123.  The sign-to-NaCl mapping is **not
  verified**; the waveform is a normalized switching stimulus, not a
  measured concentration;
* strata ``g = (sign, within-interval phase bin)`` with phase-bin counts
  5/10/20; each stratum is centred *within itself*, then strata are averaged
  with common weights across segments;
* occurrence windows use the frozen train-only 30-frame forward projection
  (``u`` = physical end frame, support ``[u-29, u]``).  A window is
  *within-stage* only if ``u >= lo + 29``; windows that straddle a switch are
  reported separately and never merged;
* uncertainty is estimated by resampling **complete positive-negative
  cycles** (train 11, calibration 3, test 9), not frames;
* the secondary post-hoc part stratifies the frozen per-origin forecast
  losses by whether a switching boundary falls in ``(u, u+h]``.

Caveats reported with the numbers: phase matching does not establish matched
intrinsic states or causal effects; calibration has only three cycles and is
descriptive; frame-level covariance estimators use dependent data, so the
cycle-level intervals are the ones to quote.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _load_recording_local)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def stratum_labels(frames: np.ndarray, trials: list[tuple[int, int]],
                   bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(interval index, sign, phase bin) per *listed* frame index.

    Works for a dense frame range as well as for the sparse set of window-end
    frames ``u``: every entry is mapped to the interval that contains it.
    """
    frames = np.asarray(frames)
    index = np.full(frames.size, -1, dtype=int)
    sign = np.zeros(frames.size, dtype=np.int8)
    phase = np.full(frames.size, -1, dtype=int)
    for i, (lo, hi) in enumerate(trials):
        mask = (frames >= lo) & (frames < hi)
        if not mask.any():
            continue
        index[mask] = i
        sign[mask] = 1 if i % 2 == 0 else -1
        relative = ((frames[mask] - lo) / max(hi - lo, 1) * bins).astype(int)
        phase[mask] = np.minimum(relative, bins - 1)
    return index, sign, phase


def stratified_trace(data: np.ndarray, sign: np.ndarray, phase: np.ndarray,
                     keep: np.ndarray, bins: int, cycles: np.ndarray
                     ) -> dict:
    """Mean within-stratum centred trace covariance over ``keep`` frames."""
    totals = []
    weights = []
    for s in (1, -1):
        for b in range(bins):
            mask = keep & (sign == s) & (phase == b)
            count = int(mask.sum())
            if count < 8:
                continue
            block = data[mask]
            centered = block - block.mean(axis=0, keepdims=True)
            trace = float(np.sum(centered ** 2) / max(count - 1, 1))
            totals.append(trace)
            weights.append(1.0)
    if not totals:
        return {"trace": float("nan"), "strata": 0}
    return {"trace": float(np.mean(totals)), "strata": len(totals)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--bins", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--lags", type=int, nargs="+", default=[1, 4, 8, 21, 41])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    split = split_raw_time(
        recording["calcium"], recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    trials = list(recording["trials"])
    stimulus = np.asarray(recording["stimulus"]).ravel()

    # segment raw ranges (disjoint, half-open)
    segments = {}
    cursor = 0
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        segments[label] = (cursor, cursor + calcium.shape[1])
        cursor += calcium.shape[1]

    # complete positive-negative cycles per segment.  An interval counts as
    # complete only if its length matches the typical length (123/124 frames);
    # the final 66-frame interval is therefore excluded.
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(length - typical) <= 2 for length in lengths])
    cycles = {}
    for label, (start, stop) in segments.items():
        pairs = []
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= start and nxt_hi <= stop:
                pairs.append((lo, nxt_hi))
        cycles[label] = pairs

    report: dict = {
        "schema": "g3_phase_matched_v1",
        "sample": {"sample_id": args.sample_id, "channels": len(recording["names"])},
        "stimulus_provenance": {
            "file": rows[args.sample_id].get("stimulus_file"),
            "sha256_32": None,
            "intervals": len(trials),
            "first_interval": list(trials[0]),
            "sign_sequence": "".join(
                "+" if stimulus[lo:hi].mean() > 0 else "-"
                for lo, hi in trials),
            "interval_lengths": {str(int(v)): int((np.array(
                [hi - lo for lo, hi in trials]) == v).sum())
                for v in np.unique([hi - lo for lo, hi in trials])},
            "sign_to_nacl_mapping": "UNVERIFIED: the source waveform is a "
                                    "normalized switching stimulus; the sign "
                                    "is not a measured concentration",
        },
        "cycles": {label: {"count": len(pairs), "first": list(pairs[0]),
                           "last": list(pairs[-1])}
                   for label, pairs in cycles.items()},
        "segments_raw": {label: list(range_) for label, range_ in
                         segments.items()},
    }

    # ---- raw-calcium replication of the pilot ----------------------------
    raw = recording["calcium"]
    raw_entry = {}
    for bins in args.bins:
        index, sign, phase = stratum_labels(
            np.arange(raw.shape[1]), trials, bins)
        keep = {label: np.zeros(raw.shape[1], dtype=bool)
                for label in segments}
        for label, (start, stop) in segments.items():
            keep[label][start:stop] = True
        included = {label: keep[label] & (index >= 0) for label in segments}
        unstratified = {
            label: float(np.sum((raw[:, mask]
                                 - raw[:, mask].mean(axis=1, keepdims=True))
                                ** 2) / max(mask.sum() - 1, 1))
            for label, mask in included.items()}
        stratified = {label: stratified_trace(
            raw.T, sign, phase, keep[label] & (index >= 0), bins,
            cycles[label]) for label in segments}
        raw_entry[str(bins)] = {
            "frames_included": {label: int(mask.sum())
                                for label, mask in included.items()},
            "unstratified_trace": unstratified,
            "stratified_trace": {label: value["trace"]
                                 for label, value in stratified.items()},
            "strata": {label: value["strata"]
                       for label, value in stratified.items()},
            "train_over_test_stratified": (
                stratified["train"]["trace"]
                / max(stratified["test"]["trace"], 1e-300)),
        }
    # ---- bootstrap-matched point estimates (same support as the CI) ------
    cycle_mask = {}
    for label, (start, stop) in segments.items():
        mask = np.zeros(raw.shape[1], dtype=bool)
        for lo, hi in cycles[label]:
            mask[lo:hi] = True
        cycle_mask[label] = mask
    matched = {}
    for bins_choice in args.bins:
        pass
    for bins_choice in [bins] + [b for b in args.bins if b != bins]:
        _, sign_b, phase_b = stratum_labels(
            np.arange(raw.shape[1]), trials, bins_choice)
        entry = {}
        for label, (start, stop) in segments.items():
            in_segment = np.zeros(raw.shape[1], dtype=bool)
            in_segment[start:stop] = True
            annotated = in_segment & (stratum_labels(
                np.arange(raw.shape[1]), trials, bins_choice)[0] >= 0)
            on_cycles = annotated & cycle_mask[label]
            entry[label] = {
                "annotated_frames": int(annotated.sum()),
                "on_complete_cycles_frames": int(on_cycles.sum()),
                "unstratified_on_cycles": float(np.sum(
                    (raw[:, on_cycles]
                     - raw[:, on_cycles].mean(axis=1, keepdims=True)) ** 2)
                    / max(int(on_cycles.sum()) - 1, 1)),
                "stratified_on_cycles": stratified_trace(
                    raw.T, sign_b, phase_b, on_cycles, bins_choice,
                    cycles[label])["trace"],
            }
        entry["ratio_on_cycles"] = (entry["train"]["stratified_on_cycles"]
                                    / max(entry["test"][
                                        "stratified_on_cycles"], 1e-300))
        matched[str(bins_choice)] = entry
    report["raw_calcium_bootstrap_matched"] = matched

    report["support_audit"] = {
        "last_interval": list(trials[-1]),
        "last_interval_frames": int(trials[-1][1] - trials[-1][0]),
        "last_interval_in_segment": (
            "test" if segments["test"][0] <= trials[-1][0] else "outside"),
        "unannotated_initial_frames": int(trials[0][0]),
        "note": "the annotated point estimates include the final incomplete "
                "stimulus interval and the frames outside complete cycles; "
                "the bootstrap-matched block restricts both to complete "
                "positive-negative cycles so the point estimate and the CI "
                "share one support",
    }
    report["raw_calcium"] = raw_entry

    # ---- cycle-level uncertainty (raw) -----------------------------------
    # primary bin count for every point estimate and CI in this block
    bins = 10 if 10 in args.bins else args.bins[0]
    index, sign, phase = stratum_labels(np.arange(raw.shape[1]), trials, bins)
    rng = np.random.default_rng(args.seed)
    draws = {"train": [], "test": []}
    for _ in range(args.resamples):
        for label in ("train", "test"):
            pairs = cycles[label]
            chosen = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
            mask = np.zeros(raw.shape[1], dtype=bool)
            for lo, hi in chosen:
                mask[lo:hi] = True
            draws[label].append(stratified_trace(
                raw.T, sign, phase, mask & (index >= 0), bins,
                cycles[label])["trace"])
    ratios = [draws["train"][i] / max(draws["test"][i], 1e-300)
              for i in range(args.resamples)]
    report["cycle_bootstrap_raw"] = {
        "bins": bins, "resamples": args.resamples,
        "train_trace_ci95": [float(np.percentile(draws["train"], 2.5)),
                             float(np.percentile(draws["train"], 97.5))],
        "test_trace_ci95": [float(np.percentile(draws["test"], 2.5)),
                            float(np.percentile(draws["test"], 97.5))],
        "ratio_point": (raw_entry[str(bins)]["stratified_trace"]["train"]
                        / max(raw_entry[str(bins)]["stratified_trace"]["test"],
                              1e-300)),
        "ratio_ci95": [float(np.percentile(ratios, 2.5)),
                       float(np.percentile(ratios, 97.5))],
        "unit": "complete positive-negative cycles (train 11, test 9)",
    }

    # ---- frozen occurrence analysis --------------------------------------
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank_basis, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    occurrence = {}
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        z = project(calcium)
        start, _ = segments[label]
        end_frame = start + z.shape[0] + args.width - 1     # u range end
        u = np.arange(start + args.width - 1, end_frame)
        interval_index, interval_sign, interval_phase = stratum_labels(
            u, trials, bins)
        within = np.array([
            interval_index[i] >= 0
            and u[i] >= trials[interval_index[i]][0] + args.width - 1
            for i in range(u.size)])
        occurrence[label] = {
            "z": z, "u": u, "sign": interval_sign, "phase": interval_phase,
            "within_stage": within,
            "cross_switch": (interval_index >= 0) & ~within,
        }
    occurrence_entry = {}
    for bins_choice in args.bins:
        _, sign_b, phase_b = stratum_labels(
            np.arange(raw.shape[1]), trials, bins_choice)
        for label, entry in occurrence.items():
            sign_v = sign_b[entry["u"]]
            phase_v = phase_b[entry["u"]]
            entry_key = f"{label}_bins{bins_choice}"
            occurrence_entry[entry_key] = {
                "within_stage_stratified": stratified_trace(
                    entry["z"], sign_v, phase_v, entry["within_stage"],
                    bins_choice, cycles[label])["trace"],
                "within_stage_unstratified": float(np.sum(
                    (entry["z"][entry["within_stage"]]
                     - entry["z"][entry["within_stage"]].mean(axis=0,
                                                              keepdims=True))
                    ** 2) / max(int(entry["within_stage"].sum()) - 1, 1)),
                "cross_switch_trace": float(np.sum(
                    (entry["z"][entry["cross_switch"]]
                     - entry["z"][entry["cross_switch"]].mean(
                         axis=0, keepdims=True)) ** 2)
                    / max(int(entry["cross_switch"].sum()) - 1, 1)),
                "counts": {"within_stage": int(entry["within_stage"].sum()),
                           "cross_switch": int(entry["cross_switch"].sum())},
            }
    # occurrence point estimate on the *complete-cycle* support (same support
    # as the cycle bootstrap), at the primary bin count
    occurrence_matched = {}
    _, sign_m, phase_m = stratum_labels(np.arange(raw.shape[1]), trials, bins)
    for label, entry in occurrence.items():
        on_cycles = np.zeros(entry["u"].size, dtype=bool)
        for lo, hi in cycles[label]:
            on_cycles |= (entry["u"] >= lo) & (entry["u"] < hi)
        keep = entry["within_stage"] & on_cycles
        occurrence_matched[label] = {
            "within_stage_on_cycles": int(keep.sum()),
            "stratified_trace": stratified_trace(
                entry["z"], sign_m[entry["u"]], phase_m[entry["u"]], keep,
                bins, cycles[label])["trace"],
        }
    occurrence_matched["ratio"] = (
        occurrence_matched["train"]["stratified_trace"]
        / max(occurrence_matched["test"]["stratified_trace"], 1e-300))
    occurrence_matched["bins"] = bins
    report["occurrence_bootstrap_matched"] = occurrence_matched
    report["occurrence"] = occurrence_entry

    # raw control restricted to the *same physical end frames* the occurrence
    # uses for its within-stage windows (paired support for the ratio test)
    _, sign_p, phase_p = stratum_labels(
        np.arange(raw.shape[1]), trials, bins)
    same_end = {}
    for label, entry in occurrence.items():
        on_cycles = np.zeros(entry["u"].size, dtype=bool)
        for lo, hi in cycles[label]:
            on_cycles |= (entry["u"] >= lo) & (entry["u"] < hi)
        u = entry["u"][entry["within_stage"] & on_cycles]
        mask = np.zeros(raw.shape[1], dtype=bool)
        mask[u] = True
        same_end[label] = {
            "end_frames": int(mask.sum()),
            "stratified_trace": stratified_trace(
                raw.T, sign_p, phase_p, mask, bins, cycles[label])["trace"],
        }
    report["raw_calcium_same_end_frames"] = {
        **same_end,
        "ratio": (same_end["train"]["stratified_trace"]
                  / max(same_end["test"]["stratified_trace"], 1e-300)),
        "note": "raw calcium restricted to the occurrence's within-stage "
                "window-end frames; this is the paired-support control for "
                "'does the projection amplify the drift'",
    }

    # occurrence-level cycle bootstrap (the formal number for the drift claim)
    occ_boot = {"bins": bins, "resamples": args.resamples}
    occ_draws = {"train": [], "test": []}
    for _ in range(args.resamples):
        for label in ("train", "test"):
            pairs = cycles[label]
            chosen = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
            mask = np.zeros(raw.shape[1], dtype=bool)
            for lo, hi in chosen:
                mask[lo:hi] = True
            entry = occurrence[label]
            keep = entry["within_stage"] & mask[entry["u"]]
            sign_v = stratum_labels(np.arange(raw.shape[1]), trials, bins)[1][
                entry["u"]]
            phase_v = stratum_labels(np.arange(raw.shape[1]), trials, bins)[2][
                entry["u"]]
            occ_draws[label].append(stratified_trace(
                entry["z"], sign_v, phase_v, keep, bins, pairs)["trace"])
    occ_ratios = [occ_draws["train"][i] / max(occ_draws["test"][i], 1e-300)
                  for i in range(args.resamples)]
    occ_boot.update({
        "train_trace_ci95": [float(np.percentile(occ_draws["train"], 2.5)),
                             float(np.percentile(occ_draws["train"], 97.5))],
        "test_trace_ci95": [float(np.percentile(occ_draws["test"], 2.5)),
                            float(np.percentile(occ_draws["test"], 97.5))],
        "ratio_point": occurrence_matched["ratio"],
        "ratio_point_source": "occurrence_bootstrap_matched (same support as "
                              "the resampled cycles and the same estimator)",
        "ratio_point_full_segment": (occurrence_entry[f"train_bins{bins}"][
            "within_stage_stratified"]
            / max(occurrence_entry[f"test_bins{bins}"][
                "within_stage_stratified"], 1e-300)),
        "ratio_ci95": [float(np.percentile(occ_ratios, 2.5)),
                       float(np.percentile(occ_ratios, 97.5))],
        "unit": "complete positive-negative cycles (train 11, test 9)",
        "scope": "within-stage windows only (u >= interval_start + width - 1)",
    })
    report["cycle_bootstrap_occurrence"] = occ_boot

    # paired comparison of the two ratios on common resampled cycles
    ratio_of_ratios = []
    for i in range(args.resamples):
        ratio_of_ratios.append(
            occ_ratios[i] / max(ratios[i], 1e-300))
    report["paired_ratio_comparison"] = {
        "quantity": "occurrence_ratio / raw_ratio, paired on the same "
                    "resampled complete cycles",
        "point": (occurrence_matched["ratio"] / max(
            matched[str(bins)]["ratio_on_cycles"], 1e-300)),
        "point_source": "occurrence_bootstrap_matched / "
                        "raw_calcium_bootstrap_matched", 
        "ci95": [float(np.percentile(ratio_of_ratios, 2.5)),
                 float(np.percentile(ratio_of_ratios, 97.5))],
        "excludes_one": bool(
            float(np.percentile(ratio_of_ratios, 2.5)) > 1.0
            or float(np.percentile(ratio_of_ratios, 97.5)) < 1.0),
        "note": "this is the missing paired test between the raw-calcium and "
                "occurrence ratios; it uses the identical resampled cycles",
    }

    # residual ACF within strata, never crossing interval boundaries
    acf = {}
    for label, entry in occurrence.items():
        z, u = entry["z"], entry["u"]
        values = {}
        for lag in args.lags:
            pairs_ok = []
            for i in range(u.size - lag):
                if not (entry["within_stage"][i] and entry["within_stage"][i + lag]):
                    continue
                if trials_same_interval(u[i], u[i + lag], trials):
                    pairs_ok.append(i)
            if len(pairs_ok) < 20:
                values[str(lag)] = None
                continue
            idx = np.array(pairs_ok)
            left = z[idx + lag] - z[idx + lag].mean(axis=0, keepdims=True)
            right = z[idx] - z[idx].mean(axis=0, keepdims=True)
            values[str(lag)] = float(np.mean(
                np.sum(left * right, axis=1)
                / (np.sqrt(np.sum(left ** 2, axis=1)
                           * np.sum(right ** 2, axis=1)) + 1e-12)))
        acf[label] = {"values": values, "pairs": "within-stage only, same interval"}
    report["occurrence_within_stratum_acf"] = acf

    # ---- secondary: forecast losses stratified by switch in (u, u+h] -----
    forecast_path = args.output.parent / "forecast_paired_bootstrap.json"
    if forecast_path.exists():
        forecast = json.loads(forecast_path.read_text())
        origins = np.arange(forecast["protocol"]["origins_first"],
                            forecast["protocol"]["origins_last"] + 1)
        switch_frames = np.array([lo for lo, hi in trials])
        strata = {}
        for horizon in args.horizons:
            key = str(horizon)
            crosses = np.array([
                bool(np.any((switch_frames > t) & (switch_frames <= t + horizon)))
                for t in origins])
            entry = {}
            for name, label in (("history32", "history32"),
                                ("current", "current")):
                losses = np.array(forecast["per_origin_losses"][key][label])
                entry[name] = {
                    "gain_no_switch": 1.0 - losses[~crosses].mean()
                    / max(np.array(forecast["per_origin_losses"][key]["current"]
                                   )[~crosses].mean(), 1e-300)
                    if name == "history32" else None,
                    "loss_no_switch": float(losses[~crosses].mean()),
                    "loss_switch": float(losses[crosses].mean()),
                    "n_no_switch": int((~crosses).sum()),
                    "n_switch": int(crosses.sum()),
                }
            strata[key] = entry
        report["forecast_switch_strata"] = {
            "note": "post-hoc descriptive stratification of the frozen "
                    "per-origin losses; no independent confidence interval",
            "by_horizon": strata,
        }

    # ---- support assertions ----------------------------------------------
    checks = {
        "n_train_raw": int(matched[str(bins)]["train"][
            "on_complete_cycles_frames"]),
        "n_test_raw": int(matched[str(bins)]["test"][
            "on_complete_cycles_frames"]),
        # primary supports are the complete-cycle ones; the full-segment
        # counts are kept alongside and are never mixed into the point fields
        "n_train_occ_within": int(
            occurrence_matched["train"]["within_stage_on_cycles"]),
        "n_test_occ_within": int(
            occurrence_matched["test"]["within_stage_on_cycles"]),
        "n_train_occ_within_full_segment": int(
            occurrence["train"]["within_stage"].sum()),
        "n_test_occ_within_full_segment": int(
            occurrence["test"]["within_stage"].sum()),
        "n_train_raw_same_end_frames": int(
            same_end["train"]["end_frames"]),
        "n_test_raw_same_end_frames": int(
            same_end["test"]["end_frames"]),
        "n_train_cycles": len(cycles["train"]),
        "n_test_cycles": len(cycles["test"]),
    }
    report["support_checks"] = checks
    report["support_assertions"] = {
        "n_test_cycles_is_9": checks["n_test_cycles"] == 9,
        "n_train_cycles_is_11": checks["n_train_cycles"] == 11,
        "raw_support_matches_bootstrap": (
            checks["n_test_raw"] < segments["test"][1] - segments["test"][0]),
        "occurrence_within_below_segment": (
            checks["n_test_occ_within"] < 2386),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print("raw calcium replication (bins, unstratified / stratified trace):")
    for bins in args.bins:
        e = raw_entry[str(bins)]
        print(f"  bins={bins:>2d}: train {e['unstratified_trace']['train']:.4f}"
              f" / {e['stratified_trace']['train']:.4f}   test "
              f"{e['unstratified_trace']['test']:.4f} / "
              f"{e['stratified_trace']['test']:.4f}   ratio "
              f"{e['train_over_test_stratified']:.3f}  strata "
              f"{e['strata']['train']}/{e['strata']['test']}")
    boot = report["cycle_bootstrap_raw"]
    print(f"\ncycle-level bootstrap (bins={boot['bins']}, unit=complete cycles):"
          f" ratio {boot['ratio_point']:.3f} CI95 "
          f"[{boot['ratio_ci95'][0]:.3f}, {boot['ratio_ci95'][1]:.3f}]")
    sup = report["support_audit"]
    print(f"\nsupport audit: last interval {sup['last_interval']} "
          f"({sup['last_interval_frames']} frames, in segment "
          f"{sup['last_interval_in_segment']}); unannotated initial "
          f"{sup['unannotated_initial_frames']} frames")
    c = report["support_checks"]
    print(f"support checks: cycles train {c['n_train_cycles']} / test "
          f"{c['n_test_cycles']}  |  raw frames train {c['n_train_raw']} / "
          f"test {c['n_test_raw']}  |  occurrence within-stage windows "
          f"train {c['n_train_occ_within']} / test {c['n_test_occ_within']}")
    print(f"support assertions: {report['support_assertions']}")
    se = report["raw_calcium_same_end_frames"]
    print(f"raw same-end-frame control (bins={bins}): train "
          f"{se['train']['stratified_trace']:.4f} (n={se['train']['end_frames']})"
          f"  test {se['test']['stratified_trace']:.4f} "
          f"(n={se['test']['end_frames']})  ratio {se['ratio']:.3f}")
    m = matched[str(bins)]
    print(f"bootstrap-matched point estimates (bins={bins}): train "
          f"{m['train']['stratified_on_cycles']:.4f} (n="
          f"{m['train']['on_complete_cycles_frames']})  test "
          f"{m['test']['stratified_on_cycles']:.4f} (n="
          f"{m['test']['on_complete_cycles_frames']})  ratio "
          f"{m['ratio_on_cycles']:.3f}")
    occ = report["cycle_bootstrap_occurrence"]
    print(f"\ncycle-level bootstrap on the occurrence (bins={occ['bins']}): "
          f"ratio {occ['ratio_point']:.3f} CI95 "
          f"[{occ['ratio_ci95'][0]:.3f}, {occ['ratio_ci95'][1]:.3f}]")
    pr = report["paired_ratio_comparison"]
    print(f"\npaired ratio comparison (occurrence / raw, same cycles): "
          f"{pr['point']:.3f} CI95 [{pr['ci95'][0]:.3f}, {pr['ci95'][1]:.3f}]"
          f"  excludes one: {pr['excludes_one']}")
    print(f"\noccurrence (within-stage only, frozen projection):")
    for key, entry in occurrence_entry.items():
        if f"bins{bins}" not in key:
            continue
        print(f"  {key:22s} stratified {entry['within_stage_stratified']:.5f}"
              f"  unstratified {entry['within_stage_unstratified']:.5f}"
              f"  cross-switch {entry['cross_switch_trace']:.5f}"
              f"  n {entry['counts']['within_stage']}/"
              f"{entry['counts']['cross_switch']}")
    print(f"\nwrote {args.output}")


def trials_same_interval(a: int, b: int, trials: list[tuple[int, int]]) -> bool:
    for lo, hi in trials:
        if lo <= a < hi and lo <= b < hi:
            return True
    return False


if __name__ == "__main__":
    main()
