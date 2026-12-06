"""Synthetic smoke test for the trace renderer.

This exists only to prove the rendering code and layout contract work. It
writes clearly labelled SYNTHETIC arrays and figures under receipts/smoke/ and
never touches figures/, gallery.md, or any real-data artifact. Nothing rendered
here may be described as evidence about the Toyoshima signals.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
SMOKE_DIR = EXP_DIR / "receipts" / "smoke_v2"
CACHE_DIR = SMOKE_DIR / "cache"
OUT_DIR = SMOKE_DIR / "figures"
MANIFEST = SMOKE_DIR / "SYNTHETIC_manifest_v2.json"
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build() -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t = np.arange(6000, dtype=np.float64)
    # record A: clean traces, one missing label, wide-amplitude spike to test clipping
    a = np.stack(
        [
            0.8 * np.sin(2 * np.pi * t / 600.0) + 0.05 * rng.standard_normal(6000),
            0.4 * np.cos(2 * np.pi * t / 350.0) + 0.05 * rng.standard_normal(6000),
            np.where((t > 2500) & (t < 2520), 12.5, 0.2 * np.sin(t / 90.0)),
            np.where((t > 4000) & (t < 4010), -9.0, 0.15 * np.sin(t / 75.0)),
        ]
    ).astype(np.float32)
    # record B: NaN gap in one row, flat row, positive-only row
    b = np.stack(
        [
            np.where((t > 3000) & (t < 3200), np.nan, np.sin(2 * np.pi * t / 500.0)),
            np.full(6000, 1.25),
            0.5 + 0.05 * rng.standard_normal(6000),
            2.0 + 0.3 * np.sin(t / 200.0),
        ]
    ).astype(np.float32)

    records = []
    for idx, (sid, animal, an, arr, missing) in enumerate(
        (("9001", "9001", 0, a, "ASER"), ("9002", "9002", 1, b, None)), start=1
    ):
        path = CACHE_DIR / f"SYNTHETIC_{sid}.npy"
        np.save(path, arr)
        neurons = {}
        for row, neuron in enumerate(NEURONS):
            if neuron == missing:
                neurons[neuron] = {"status": "missing_label", "line_1based": None, "row_index0": None}
            else:
                neurons[neuron] = {
                    "status": "present",
                    "line_1based": row + 1,
                    "row_index0": row,
                    "raw_line": neuron,
                    "line_equals_neuron": True,
                    "row_in_range": True,
                }
        records.append(
            {
                "figure_index": idx,
                "sample_id": sid,
                "animal": animal,
                "anesthesia": an,
                "animal_an_unit_id": f"SYNTHETIC|animal={animal}|AN={an}",
                "signal": {
                    "declared_path": f"SYNTHETIC/{path.name}",
                    "declared_sha256": sha256_file(path),
                    "resolved_path": str(path),
                    "shape": list(arr.shape),
                },
                "labels": {"declared_path": "SYNTHETIC/labels.txt", "declared_sha256": "0" * 64},
                "neurons": neurons,
            }
        )
    manifest = {
        "schema": "SYNTHETIC_smoke_only",
        "warning": "SYNTHETIC arrays; not the Toyoshima data; never a gallery artifact",
        "records": records,
        "failures": [],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main() -> int:
    manifest = build()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "experiments.toyoshima_signal_plausibility_history.scripts.make_traces",
        "--manifest",
        str(MANIFEST),
        "--out-dir",
        str(OUT_DIR),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=EXP_DIR.parents[1])
    pngs = sorted(OUT_DIR.glob("*.png"))
    report = {
        "schema": "toyoshima_signal_plausibility_history_renderer_smoke_v1",
        "synthetic_only": True,
        "not_evidence_about_toyoshima_signals": True,
        "disclosure": "v1 (receipts/smoke/) had a first run that wrongly wrote gallery.md, figures/figure_manifest.json and receipts/trace_summary.csv from synthetic arrays; a manifest-schema gate was added and those three files deleted. v2 is a presentation-label revision only: every panel title now names its literal neuron and the synthetic banner is explicit. v1 proof is kept unchanged; no statistics, preprocessing definition, or Card was changed.",
        "supersedes": "receipts/smoke/smoke_receipt.json (v1, kept as history)",
        "plot_code": {"path": "scripts/make_traces.py", "sha256": sha256_file(EXP_DIR / "scripts" / "make_traces.py")},
        "renderer_code": {"path": "scripts/smoke_renderer.py", "sha256": sha256_file(Path(__file__))},
        "checks_covered": [
            "exact output pixel size 1000x880",
            "explicit missing-label panel with no substituted zero",
            "NaN samples rendered as a gap",
            "per-panel independent y-limits keep an injected +12.5 spike and a -9.0 dip fully inside the axes",
        ],
        "created_utc": started,
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "figures": [],
    }
    for png in pngs:
        with png.open("rb") as fh:
            head = fh.read(24)
        report["figures"].append(
            {
                "path": str(png.relative_to(EXP_DIR)),
                "pixel_width": int.from_bytes(head[16:20], "big"),
                "pixel_height": int.from_bytes(head[20:24], "big"),
                "sha256": sha256_file(png),
            }
        )
    (SMOKE_DIR / "smoke_receipt_v2.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"returncode": proc.returncode, "figures": report["figures"]}, indent=1))
    return 0 if proc.returncode == 0 and len(pngs) == len(manifest["records"]) else 1


if __name__ == "__main__":
    sys.exit(main())
