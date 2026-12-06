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

from decoder.c22_event_calibration import EventHeteroscedasticScale, latest_matured_q

DEFAULT_RAW_PATH = ROUND_DIR / "d2_c22_residuals.npz"
DEFAULT_OUT_PATH = ROUND_DIR / "d2_c22_event_results.json"
FIXED_ONSET_BETA2 = 0.25  # pre-registered conservative onset inflation; q/b0/b1 are causal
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
    sensitivity: dict[str, dict[str, Any]] = {}
    for rec in records:
        H = rec["H_step"]
        origins = rec["origins"]
        stream_o = rec["stream_origins"]
        onset = rec["onset_kept"]
        if not np.any(onset):
            continue
        active_test = (np.asarray(rec["stim_risk"], dtype=np.float64) > 0.0).astype(np.float64)
        for arm, payload in rec["arms"].items():
            e_stream = payload["e_stream"]
            e_test = payload["e_test"]
            sigma0 = payload["sigma0"]
            q_stream, valid_stream = latest_matured_q(stream_o, stream_o, e_stream, H, maturity_steps=6)
            q_test, valid_test = latest_matured_q(origins, stream_o, e_stream, H, maturity_steps=6)
            if np.count_nonzero(valid_stream) < 8:
                continue
            q_fill = float(np.nanmedian(q_stream[valid_stream]))
            q_stream = np.where(valid_stream, q_stream, q_fill)
            q_test = np.where(valid_test, q_test, q_fill)
            event = EventHeteroscedasticScale().fit(
                q_stream[valid_stream],
                np.zeros(int(np.count_nonzero(valid_stream)), dtype=np.float64),
                e_stream[valid_stream],
                sigma0,
            )
            # b0/b1 are causal (stream), b2 is the pre-registered conservative onset prior.
            cal_err2 = np.sum(payload["e_cal"] ** 2, axis=1)
            cal_p90 = float(np.quantile(cal_err2, 0.90)) if cal_err2.size else None
            test_err2 = np.sum(e_test * e_test, axis=1)
            labels = test_err2 > cal_p90 if cal_p90 is not None else None
            static = EventHeteroscedasticScale.scores(
                e_test[onset], sigma0, np.ones(int(np.count_nonzero(onset))), labels=labels[onset] if labels is not None else None, cal_p90=cal_p90
            )
            chosen = None
            for b2 in ONSET_BETA2_GRID:
                event.beta = np.array([event.beta[0], event.beta[1], float(b2)])
                scales = event.scale(q_test, active_test)
                fitted = EventHeteroscedasticScale.scores(
                    e_test[onset], sigma0, scales[onset], labels=labels[onset] if labels is not None else None, cal_p90=cal_p90
                )
                sensitivity.setdefault(arm, {}).setdefault(f"{b2:g}", []).append(fitted)
                if abs(float(b2) - FIXED_ONSET_BETA2) < 1e-12:
                    chosen = {
                        "event_scale": fitted,
                        "mean_scale_onset": float(np.mean(scales[onset])),
                    }
            if chosen is None:
                raise RuntimeError("fixed onset beta2 missing from grid")
            rows.append(
                {
                    "record_id": rec["record_id"],
                    "arm": arm,
                    "n_onset": int(np.count_nonzero(onset)),
                    "beta_stream": np.array([event.beta[0], event.beta[1], 0.0]).tolist(),
                    "fixed_onset_beta2": float(FIXED_ONSET_BETA2),
                    "static": static,
                    "event_scale": chosen["event_scale"],
                    "mean_scale_onset": chosen["mean_scale_onset"],
                }
            )

    summary = {}
    for arm in ("NoDriver", "IsoKnown"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "n_records": len(arm_rows),
            "n_onset_total": int(np.sum([r["n_onset"] for r in arm_rows])),
            "static": {
                key: _mean_or_none([r["static"].get(key) for r in arm_rows])
                for key in ("nll", "marginal90", "joint90", "width90", "auroc_high_error")
            },
            "event_scale": {
                key: _mean_or_none([r["event_scale"].get(key) for r in arm_rows])
                for key in ("nll", "marginal90", "joint90", "width90", "auroc_high_error")
            },
            "mean_beta_stream": np.mean([r["beta_stream"] for r in arm_rows], axis=0).tolist() if arm_rows else None,
            "sensitivity_fixed_beta2": {
                b2: {
                    key: _mean_or_none([r.get(key) for r in vals])
                    for key in ("nll", "marginal90", "joint90", "width90", "auroc_high_error")
                }
                for b2, vals in sensitivity.get(arm, {}).items()
            },
        }
    payload = {
        "schema": "magi_d.d2_c22_event_results.v1",
        "raw_path": str(raw_path),
        "fixed_onset_beta2": float(FIXED_ONSET_BETA2),
        "onset_beta2_grid": list(ONSET_BETA2_GRID),
        "summary": summary,
        "records": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="D2 C22 W24 onset event-scale check.")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    if args.capture:
        capture_c22(args.raw)
        return
    res = analyze(args.raw, args.output)
    for arm, s in res["summary"].items():
        print(f"{arm}: n={s['n_records']} onset={s['n_onset_total']}")
        print(f"  static  joint90={s['static']['joint90']:.4f} marg90={s['static']['marginal90']:.4f} nll={s['static']['nll']:.4f} auroc={s['static']['auroc_high_error']}")
        print(f"  event   joint90={s['event_scale']['joint90']:.4f} marg90={s['event_scale']['marginal90']:.4f} nll={s['event_scale']['nll']:.4f} auroc={s['event_scale']['auroc_high_error']}")


if __name__ == "__main__":
    main()
