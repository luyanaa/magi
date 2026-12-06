"""D2 C22 W24-onset event-heteroscedasticity reanalysis.

Two modes:
  --capture  monkeypatches the frozen C22 probabilistic auditor to save per-origin
             9D residuals, then runs the unmodified C22 replay.
  --analyze  fits the D2 event-scale model on pre-test stream residuals and
             evaluates W24 onset coverage / NLL / AUROC.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for p in (REPO_ROOT, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder.c22_event_calibration import EventHeteroscedasticScale, latest_matured_q, rank_auc
import h6_c20_probabilistic_and_event_locked_card as c20

DEFAULT_RAW_PATH = ROUND_DIR / "d2_c22_residuals.npz"
DEFAULT_OUT_PATH = ROUND_DIR / "d2_c22_event_results.json"
FIXED_ONSET_BETA2 = 0.25  # exploratory sensitivity grid; b2=0.0 is purely pre-test calibrated
ONSET_BETA2_GRID = (0.0, 0.25, 0.50, 0.75)


def capture_c22(raw_path: Path = DEFAULT_RAW_PATH) -> None:
    import h6_c22_calibration as cal
    import h6_c22_target_validation_audit as c22

    captured: list[dict[str, Any]] = []
    original = cal.audit_probabilistic_record

    def wrapper(**kwargs):
        result = original(**kwargs)
        try:
            windows = kwargs["windows"]
            masks = kwargs["masks"]
            arm_payload: dict[str, Any] = {}
            for arm in ("NoDriver", "IsoKnown"):
                if arm not in windows.get("W_24", {}):
                    continue
                e_fit, e_cal, e_stream, e_test = [np.asarray(v, dtype=np.float64) for v in windows["W_24"][arm]]
                calibration = result["summary"]["windows"]["W_24"]["mean_arms"][arm]["calibration"]
                arm_payload[arm] = {
                    "e_fit": e_fit,
                    "e_cal": e_cal,
                    "e_stream": e_stream,
                    "e_test": e_test,
                    "sigma0": np.asarray(calibration["sigma0_9x9"], dtype=np.float64),
                    "temperature": float(calibration["temperature"]),
                }
            captured.append(
                {
                    "record_id": str(kwargs["record_id"]),
                    "H_step": int(kwargs["H_step"]),
                    "cycle_frames": int(kwargs["cycle_frames"]),
                    "origins": np.asarray(kwargs["origins"], dtype=np.int64),
                    "cids": np.asarray(kwargs["cids"], dtype=np.int64),
                    "stream_origins": np.asarray(kwargs["stream_origins"], dtype=np.int64),
                    "onset_kept": np.asarray(masks["onset_kept"], dtype=bool),
                    "all": np.asarray(masks["all"], dtype=bool),
                    "stim_risk": np.asarray((kwargs.get("stim_risk") or {}).get("W_24", np.zeros(len(kwargs["origins"]))), dtype=np.float64),
                    "arms": arm_payload,
                }
            )
        except Exception as exc:  # never break the frozen C22 audit
            print(f"[capture] failed for {kwargs.get('record_id')}: {exc}", flush=True)
        return result

    cal.audit_probabilistic_record = wrapper
    try:
        c22.run_audit()
    finally:
        cal.audit_probabilistic_record = original

    arrays: dict[str, np.ndarray] = {"record_ids": np.asarray([r["record_id"] for r in captured])}
    metadata = []
    for i, r in enumerate(captured):
        meta = {"record_id": r["record_id"], "H_step": r["H_step"], "cycle_frames": r["cycle_frames"]}
        metadata.append(meta)
        arrays[f"origins_{i}"] = r["origins"]
        arrays[f"cids_{i}"] = r["cids"]
        arrays[f"stream_origins_{i}"] = r["stream_origins"]
        arrays[f"onset_kept_{i}"] = r["onset_kept"]
        arrays[f"all_{i}"] = r["all"]
        arrays[f"stim_risk_{i}"] = r["stim_risk"]
        for arm, payload in r["arms"].items():
            for key, value in payload.items():
                arrays[f"{arm}_{key}_{i}"] = value
    arrays["metadata_json"] = np.asarray(json.dumps(metadata))
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_path, **arrays)
    print(f"[capture] saved {len(captured)} records to {raw_path}", flush=True)


def _load_records(raw_path: Path) -> list[dict[str, Any]]:
    data = np.load(raw_path, allow_pickle=False)
    meta = json.loads(str(data["metadata_json"]))
    out = []
    for i, m in enumerate(meta):
        rec = {"record_id": m["record_id"], "H_step": int(m["H_step"]), "cycle_frames": int(m["cycle_frames"])}
        for key in ("origins", "cids", "stream_origins", "onset_kept", "all", "stim_risk"):
            rec[key] = np.asarray(data[f"{key}_{i}"])
        rec["arms"] = {}
        for arm in ("NoDriver", "IsoKnown"):
            prefix = f"{arm}_"
            if f"{prefix}e_test_{i}" not in data:
                continue
            rec["arms"][arm] = {
                "e_fit": np.asarray(data[f"{prefix}e_fit_{i}"]),
                "e_cal": np.asarray(data[f"{prefix}e_cal_{i}"]),
                "e_stream": np.asarray(data[f"{prefix}e_stream_{i}"]),
                "e_test": np.asarray(data[f"{prefix}e_test_{i}"]),
                "sigma0": np.asarray(data[f"{prefix}sigma0_{i}"]),
                "temperature": float(data[f"{prefix}temperature_{i}"]),
            }
        out.append(rec)
    return out


def _mean_or_none(values: Sequence[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def analyze(raw_path: Path = DEFAULT_RAW_PATH, out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    records = _load_records(raw_path)
    rows = []
    sensitivity: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for rec in records:
        H = rec["H_step"]
        cycle_frames = rec["cycle_frames"]
        origins = rec["origins"]
        stream_o = rec["stream_origins"]
        onset = rec["onset_kept"]
        all_mask = rec["all"]
        if not np.any(onset):
            continue
        active_test = (np.asarray(rec["stim_risk"], dtype=np.float64) > 0.0).astype(np.float64)
        for arm, payload in rec["arms"].items():
            e_stream = payload["e_stream"]
            e_test = payload["e_test"]
            sigma0 = payload["sigma0"]
            chol = np.linalg.cholesky(sigma0)
            q_stream, valid_stream = latest_matured_q(stream_o, stream_o, e_stream, H, maturity_steps=6)
            q_test, valid_test = latest_matured_q(origins, stream_o, e_stream, H, maturity_steps=6)
            # Strictly pre-test matured stream origins ONLY: zero overlap with test period!
            pre_mask = valid_stream & ((stream_o + 6 * H) <= int(origins.min()))
            if np.count_nonzero(pre_mask) < 8:
                continue
            q_fill = float(np.nanmedian(q_stream[pre_mask]))
            q_test_filled = np.where(valid_test, q_test, q_fill)

            event = EventHeteroscedasticScale().fit(
                q_stream[pre_mask],
                np.zeros(int(np.count_nonzero(pre_mask)), dtype=np.float64),
                e_stream[pre_mask],
                sigma0,
            )
            beta_pretest = event.beta.copy()

            online_scales = c20.compute_causal_online_scale_stream(
                stream_origins=stream_o,
                e_stream_9d=e_stream,
                chol_sigma0=chol,
                eval_origins=origins,
                cycle_frames=cycle_frames,
                H_step=H,
            )

            cal_err2 = np.sum(payload["e_cal"] ** 2, axis=1)
            cal_p90 = float(np.quantile(cal_err2, 0.90)) if cal_err2.size else None
            test_err2 = np.sum(e_test * e_test, axis=1)
            labels = test_err2 > cal_p90 if cal_p90 is not None else None

            layer_results: dict[str, Any] = {}
            for layer_name, mask in (("onset_kept", onset), ("all", all_mask)):
                lbl_m = labels[mask] if labels is not None else None
                static_m = EventHeteroscedasticScale.scores(
                    e_test[mask], sigma0, np.ones(int(np.count_nonzero(mask))), labels=lbl_m, cal_p90=cal_p90
                )
                online_m = EventHeteroscedasticScale.scores(
                    e_test[mask], sigma0, online_scales[mask], labels=lbl_m, cal_p90=cal_p90
                )
                q_auc = rank_auc(q_test_filled[mask], lbl_m) if lbl_m is not None else None

                # Pure data-driven pre-test fit (b2=0.0) and exploratory fixed-b2 sensitivity.
                event_b0 = None
                event_b25 = None
                for b2 in ONSET_BETA2_GRID:
                    event.beta = np.array([beta_pretest[0], beta_pretest[1], float(b2)])
                    scales = event.scale(q_test_filled, active_test)
                    fitted = EventHeteroscedasticScale.scores(
                        e_test[mask], sigma0, scales[mask], labels=lbl_m, cal_p90=cal_p90
                    )
                    sensitivity.setdefault(layer_name, {}).setdefault(arm, {}).setdefault(f"{b2:g}", []).append(fitted)
                    if abs(float(b2)) < 1e-12:
                        event_b0 = fitted
                    if abs(float(b2) - FIXED_ONSET_BETA2) < 1e-12:
                        event_b25 = fitted

                layer_results[layer_name] = {
                    "n": int(np.count_nonzero(mask)),
                    "static": static_m,
                    "online_scale": online_m,
                    "latest_matured_q_auroc": q_auc,
                    "event_scale_pretest_b0": event_b0,
                    "event_scale_exploratory_b25": event_b25,
                }

            rows.append(
                {
                    "record_id": rec["record_id"],
                    "arm": arm,
                    "n_pretest_matured": int(np.count_nonzero(pre_mask)),
                    "n_onset": int(np.count_nonzero(onset)),
                    "n_all": int(np.count_nonzero(all_mask)),
                    "beta_pretest": [float(beta_pretest[0]), float(beta_pretest[1]), 0.0],
                    "layers": layer_results,
                }
            )

    summary = {}
    for arm in ("NoDriver", "IsoKnown"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        arm_summary: dict[str, Any] = {
            "n_records": len(arm_rows),
            "n_pretest_matured_median": float(np.median([r["n_pretest_matured"] for r in arm_rows])) if arm_rows else 0.0,
            "n_onset_total": int(np.sum([r["n_onset"] for r in arm_rows])),
            "mean_beta_pretest": np.mean([r["beta_pretest"] for r in arm_rows], axis=0).tolist() if arm_rows else None,
            "layers": {},
        }
        for layer_name in ("onset_kept", "all"):
            layer_agg: dict[str, Any] = {}
            for mode in ("static", "online_scale", "event_scale_pretest_b0", "event_scale_exploratory_b25"):
                layer_agg[mode] = {
                    key: _mean_or_none([r["layers"][layer_name][mode].get(key) for r in arm_rows])
                    for key in ("nll", "marginal90", "joint90", "width90", "auroc_high_error")
                }
            layer_agg["latest_matured_q_auroc"] = _mean_or_none(
                [r["layers"][layer_name].get("latest_matured_q_auroc") for r in arm_rows]
            )
            layer_agg["sensitivity_fixed_beta2"] = {
                b2: {
                    key: _mean_or_none([entry.get(key) for entry in vals])
                    for key in ("nll", "marginal90", "joint90", "width90", "auroc_high_error")
                }
                for b2, vals in sensitivity.get(layer_name, {}).get(arm, {}).items()
            }
            arm_summary["layers"][layer_name] = layer_agg
        summary[arm] = arm_summary

    payload = {
        "schema": "magi_d.d2_c22_event_results.v2",
        "raw_path": str(raw_path),
        "strict_pretest_filter": "stream_origins + 6*H_step <= min(origins)",
        "fixed_onset_beta2_exploratory": float(FIXED_ONSET_BETA2),
        "onset_beta2_grid": list(ONSET_BETA2_GRID),
        "summary": summary,
        "records": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="D2 C22 W24 onset event-scale check (strict pre-test).")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    if args.capture:
        capture_c22(args.raw)
        return
    res = analyze(args.raw, args.output)
    for arm, s in res["summary"].items():
        print(f"{arm}: n={s['n_records']} pretest_med={s['n_pretest_matured_median']:.0f} onset={s['n_onset_total']}")
        for lname in ("onset_kept", "all"):
            l = s["layers"][lname]
            print(f"  [{lname}]")
            for m in ("static", "online_scale", "event_scale_pretest_b0", "event_scale_exploratory_b25"):
                v = l[m]
                print(f"    {m:28s} joint90={v['joint90']:.4f} marg90={v['marginal90']:.4f} nll={v['nll']:.4f} auroc={v['auroc_high_error']}")
            print(f"    latest_matured_q_auroc       = {l['latest_matured_q_auroc']}")


if __name__ == "__main__":
    main()
