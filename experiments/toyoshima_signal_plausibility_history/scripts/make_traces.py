"""Render one 4-panel trace figure per cohort record from the stored arrays.

Design contract:
  * 20 figures in the frozen source-plan order (never ordered by loss or risk);
  * all 6000 stored samples plotted, no decimation, smoothing, filtering,
    resampling, detrending, or normalization added in this round;
  * one subplot per literal primary neuron (ASEL/ASER/BAGL/BAGR), each with its
    own y-axis, scaled to that row's exact finite min/max so no peak or trough
    is clipped, and with an explicit note that the axis is independent;
  * a neuron whose literal label is absent gets an explicit missing panel; no
    zero line is substituted;
  * NaN samples render as gaps.

Inputs: the preflight manifest given by --manifest (row mapping, hashes) + the .npy files.
Outputs: figures/*.png, figures/figure_manifest.json, receipts/trace_summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
MANIFEST = EXP_DIR / "receipts" / "input_manifest.json"
FIG_DIR = EXP_DIR / "figures"
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
COLORS = {"ASEL": "#1f4e79", "ASER": "#8b2f1f", "BAGL": "#2f6b3a", "BAGR": "#6b4a86"}
N_SAMPLES = 6000
DPI = 100
FIGSIZE = (10.0, 8.8)
MISSING_FACE = "#f2f2f2"
REAL_MANIFEST_SCHEMA = "toyoshima_signal_plausibility_history_input_manifest_v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def draw_panel(ax, neuron, rec, tag, show_x):
    spec = rec["neurons"][neuron]
    ax.set_facecolor("white")
    ax.set_title(
        f"{neuron}" if spec["status"] == "present" else f"{neuron} — label missing",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color=COLORS[neuron] if spec["status"] == "present" else "#6b6b6b",
    )
    if spec["status"] != "present":
        ax.set_facecolor(MISSING_FACE)
        ax.text(
            0.5,
            0.5,
            f"no literal label for {neuron} in {Path(rec['labels']['declared_path']).name}\n"
            "row not plotted — nothing substituted for 0",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#444444",
            linespacing=1.5,
        )
        ax.set_yticks([])
        ax.set_ylabel(f"{neuron}\n(no row)", fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    else:
        row = spec["row_index0"]
        y = np.asarray(rec["_array"][row], dtype=np.float64)
        finite = np.isfinite(y)
        n_finite = int(finite.sum())
        if n_finite == 0:
            ax.text(0.5, 0.5, f"{neuron}: row {row} has no finite samples", transform=ax.transAxes, ha="center", va="center")
            ax.set_yticks([])
        else:
            x = np.arange(N_SAMPLES)
            ax.plot(x, y, color=COLORS[neuron], linewidth=0.85, solid_joinstyle="round")
            ymin = float(np.min(y[finite]))
            ymax = float(np.max(y[finite]))
            span = ymax - ymin
            pad = 0.04 * span if span > 0 else 0.05
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.axhline(0.0, color="#999999", linewidth=0.6, linestyle=":", zorder=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
            ax.set_ylabel("stored scaled\nYC2.60 ratio", fontsize=8.5)
            ax.text(
                0.995,
                1.02,
                f"row {row} (1-based {spec['line_1based']}) · n={n_finite:,} · "
                f"min {ymin:.3f} · max {ymax:.3f} · own y-axis",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.6,
                color="#555555",
            )
            ax.grid(True, axis="both", color="#e6e6e6", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax.set_xlim(0, N_SAMPLES - 1)
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000, N_SAMPLES - 1])
    if show_x:
        ax.set_xlabel("stored sample index (0..5999; not a verified physical clock)", fontsize=8.5)
    else:
        ax.tick_params(labelbottom=False)
    ax.tick_params(axis="both", labelsize=8)
    ax.text(-0.075, 0.5, tag, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=7, color="#888888")


def render(rec, out_path: Path, synthetic: bool = False) -> dict:
    fig, axes = plt.subplots(4, 1, figsize=FIGSIZE, dpi=DPI, sharex=True, layout="constrained")
    fig.get_layout_engine().set(rect=(0.0, 0.085, 1.0, 0.895 if synthetic else 0.915))
    for i, neuron in enumerate(NEURONS):
        draw_panel(axes[i], neuron, rec, f"{i + 1}/4", i == 3)
    present = [n for n in NEURONS if rec["neurons"][n]["status"] == "present"]
    missing = [n for n in NEURONS if rec["neurons"][n]["status"] != "present"]
    headline = (
        f"record {rec['sample_id']}  ·  animal {rec['animal']}  ·  AN={rec['anesthesia']}  ·  "
        f"{rec['signal']['shape'][0]} stored channels  ·  {rec['figure_index']}/20"
    )
    if synthetic:
        fig.suptitle(
            "SYNTHETIC renderer smoke — not biological data\n" + headline,
            fontsize=10.5,
            color="#a11b1b",
            fontweight="bold",
        )
    else:
        fig.suptitle(headline, fontsize=11)
    fig.text(
        0.5,
        0.007,
        f"source {rec['signal']['declared_path']}  ·  sha256 {rec['signal']['declared_sha256'][:16]}…  ·  stored float32 plotted as-is: "
        "no smoothing, decimation, filtering, detrending, or normalization added this round",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color="#666666",
    )
    fig.text(
        0.5,
        0.030,
        "each panel has its own y-axis (exact row min/max, nothing clipped)  ·  dotted line = 0 = upstream per-trace mean  ·  "
        "x = stored sample index, not a verified physical clock",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color="#666666",
    )
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)
    with out_path.open("rb") as fh:
        head = fh.read(24)
    width = int.from_bytes(head[16:20], "big")
    height = int.from_bytes(head[20:24], "big")
    return {
        "figure": os.path.relpath(out_path.resolve(), str(EXP_DIR)),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "pixel_width": width,
        "pixel_height": height,
        "present_neurons": present,
        "missing_neurons": missing,
    }


def render_gallery(fig_manifest: dict, rows: list, manifest_ref: str) -> str:
    by_slot = {(r["sample_id"], r["neuron"]): r for r in rows}
    out = [
        "# Gallery — stored scaled YC2.60 ratio traces (20 records, 4 literal neurons each)",
        "",
        "Generated by `scripts/make_traces.py` from the actual stored arrays; every PNG below has its own sha256.",
        "Order is the frozen source-plan record order, not an ordering by loss, risk, or visual quality.",
        "",
        "| # | record | animal | AN | figure | present rows | missing (panel drawn, no data) | PNG sha256 |",
        "|---:|---|---:|---:|---|---|---|---|",
    ]
    for fig in fig_manifest["figures"]:
        sid = fig["sample_id"]
        cells = []
        for neuron in NEURONS:
            r = by_slot.get((sid, neuron))
            cells.append(f"{neuron} row {r['row_index0']} (n={r['n_finite']:,}, {float(r['min']):.2f}…{float(r['max']):.2f})" if r and r["label_status"] == "present" else "")
        out.append(
            "| {i} | {sid} | {animal} | {an} | [{name}]({link}) | {pres} | {miss} | `{sha}` |".format(
                i=fig["figure_index"],
                sid=sid,
                animal=fig["animal"],
                an=fig["anesthesia"],
                name=Path(fig["figure"]).name,
                link=fig["figure"],
                pres="; ".join(c for c in cells if c),
                miss=", ".join(fig["missing_neurons"]) or "none",
                sha=fig["sha256"][:16],
            )
        )
    out += [
        "",
        "## Read ranges and transforms",
        "",
        "- Source arrays: `../data_ladder/c_elegans_salt/calcium/{sample_id}.npy`, `float32`, shape `(channels, 6000)`, read with `np.load(..., mmap_mode='r', allow_pickle=False)`.",
        f"- Row selection: the single row whose `calcium_ids/{{sample_id}}.txt` line equals the literal neuron name at the 1-based line frozen in `source_plan.json`; verified one-to-one in `{manifest_ref}`.",
        "- Samples plotted: all stored indices 0..5999 per row. No decimation, smoothing, filtering, detrending, resampling, or normalization was added in this round.",
        "- Upstream processing already baked into these arrays: 5-point CFP/YFP median filtering, outlier median filling, linear detrending of the YFP/CFP ratio, per-trace mean subtraction and standard-deviation scaling. The y-axis is therefore a stored scaled YC2.60 ratio, not voltage, raw ratio, or dF/F.",
        "- Missing literal label: the panel is drawn with an explicit message and no data; 0 is never substituted.",
        "",
    ]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(FIG_DIR))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--limit", type=int, default=0, help="render only the first N records (smoke)")
    ap.add_argument("--sample-ids", nargs="*", default=None)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        manifest_ref = str(manifest_path.resolve().relative_to(EXP_DIR))
    except ValueError:
        manifest_ref = str(manifest_path.resolve())
    is_real_input = manifest.get("schema") == REAL_MANIFEST_SCHEMA
    if manifest.get("failures"):
        print("preflight recorded failures; refusing to plot", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    records = manifest["records"]
    if args.sample_ids:
        records = [r for r in records if r["sample_id"] in set(args.sample_ids)]
    if args.limit:
        records = records[: args.limit]

    if is_real_input:
        targets = [
            out_dir / f"record{rec['figure_index']:02d}_sample{rec['sample_id']}_traces.png"
            for rec in records
        ]
        if not args.limit and not args.sample_ids:
            targets += [
                EXP_DIR / "figures" / "figure_manifest.json",
                EXP_DIR / "gallery.md",
                EXP_DIR / "receipts" / "trace_summary.csv",
            ]
        existing = [str(p) for p in targets if p.exists()]
        if existing:
            print("refusing to overwrite existing real outputs: " + ", ".join(existing), file=sys.stderr)
            return 3
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    figs = []
    for rec in records:
        arr = np.load(rec["signal"]["resolved_path"], mmap_mode="r", allow_pickle=False)
        rec["_array"] = arr
        out_path = out_dir / f"record{rec['figure_index']:02d}_sample{rec['sample_id']}_traces.png"
        meta = render(rec, out_path, synthetic=not is_real_input)
        meta.update(
            {
                "figure_index": rec["figure_index"],
                "sample_id": rec["sample_id"],
                "animal": rec["animal"],
                "anesthesia": rec["anesthesia"],
                "signal_sha256": rec["signal"]["declared_sha256"],
                "label_sha256": rec["labels"]["declared_sha256"],
            }
        )
        figs.append(meta)
        for neuron in NEURONS:
            spec = rec["neurons"][neuron]
            if spec["status"] == "present":
                y = np.asarray(arr[spec["row_index0"]], dtype=np.float64)
                finite = np.isfinite(y)
                rows.append(
                    {
                        "figure_index": rec["figure_index"],
                        "sample_id": rec["sample_id"],
                        "animal": rec["animal"],
                        "AN": rec["anesthesia"],
                        "neuron": neuron,
                        "label_status": "present",
                        "row_index0": spec["row_index0"],
                        "line_1based": spec["line_1based"],
                        "n_samples": N_SAMPLES,
                        "n_finite": int(finite.sum()),
                        "n_nan": int((~finite).sum()),
                        "min": float(np.min(y[finite])) if finite.any() else "",
                        "max": float(np.max(y[finite])) if finite.any() else "",
                        "mean": float(np.mean(y[finite])) if finite.any() else "",
                        "sd": float(np.std(y[finite], ddof=0)) if finite.any() else "",
                    }
                )
            else:
                rows.append(
                    {
                        "figure_index": rec["figure_index"],
                        "sample_id": rec["sample_id"],
                        "animal": rec["animal"],
                        "AN": rec["anesthesia"],
                        "neuron": neuron,
                        "label_status": "missing_label",
                        "row_index0": "",
                        "line_1based": "",
                        "n_samples": N_SAMPLES,
                        "n_finite": "",
                        "n_nan": "",
                        "min": "",
                        "max": "",
                        "mean": "",
                        "sd": "",
                    }
                )
        del rec["_array"]

    if is_real_input and not args.limit and not args.sample_ids:
        csv_path = EXP_DIR / "receipts" / "trace_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        fig_manifest = {
            "schema": "toyoshima_signal_plausibility_history_figure_manifest_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input_manifest": {"path": manifest_ref, "sha256": sha256_file(manifest_path)},
            "render": {
                "dpi": DPI,
                "figsize_inches": list(FIGSIZE),
                "layout": "constrained",
                "bbox_inches": "figure (exact pixel size, no tight crop)",
                "per_panel_ylim": "exact finite min/max of that row, padded 4% of its own span",
                "decimation_or_filter": "none",
            },
            "figures": figs,
        }
        (EXP_DIR / "figures" / "figure_manifest.json").write_text(
            json.dumps(fig_manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (EXP_DIR / "gallery.md").write_text(render_gallery(fig_manifest, rows, manifest_ref), encoding="utf-8")
    print(json.dumps({"rendered": len(figs), "out_dir": str(out_dir)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
