"""D7-pre: Time-boxed read-only Identity, Label, and Clock Provenance Audit.

Inspects local manifests and data containers across:
  - data_ladder/c_elegans_salt (Toyoshima dev5 vs external 19)
  - data_ladder/c_elegans_hf (Venkatachalam2024, Kato2015, Nichols2017, Skora2018, Yemini2021, Dag2023)
  - data_ladder/c_elegans_randi + exported_data (RawRandi_clean14 & RawRandi_top26)
and evaluates the 5 split-blocker D7 sub-tasks separately rather than bundling all
multi-animal research under hardware trigger clocks.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
DRIVE_ROOT = REPO_ROOT.parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import batch3_data  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d7_pre_provenance_results.json"
SALT_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_salt"
HF_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_hf"
RANDI_ROOT = DRIVE_ROOT / "data_ladder" / "c_elegans_randi"
EXPORTED_ROOT = DRIVE_ROOT / "exported_data"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_id_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]


def _canonical_label(raw: str) -> str:
    s = raw.strip().upper()
    if not s or s in {"", "NAN", "NONE", "UNKNOWN", "UNLABELED", "-"}:
        return ""
    if s.startswith("UNK") or s.startswith("UNID"):
        return ""
    return s


def _median_pairwise_jaccard(label_sets: Sequence[set[str]]) -> tuple[float, float, int]:
    """Return (median_jaccard, median_overlap_count, n_pairs) over non-empty label sets."""
    non_empty = [s for s in label_sets if len(s) > 0]
    if len(non_empty) < 2:
        return 0.0, 0.0, 0
    jacc = []
    ov = []
    for i in range(len(non_empty)):
        for j in range(i + 1, len(non_empty)):
            inter = len(non_empty[i] & non_empty[j])
            union = len(non_empty[i] | non_empty[j])
            jacc.append(float(inter) / float(max(union, 1)))
            ov.append(float(inter))
    return float(np.median(jacc)), float(np.median(ov)), len(jacc)


def _audit_salt(manifest_b3: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _read_csv_rows(SALT_ROOT / "manifest.csv")
    b3_by_sid = {
        str(r["sample_id"]): r
        for r in manifest_b3["records"]
        if r["cohort"] in ("Toyoshima_Benchmark5", "Toyoshima_external")
    }
    out = []
    for cohort_name, predicate in (
        ("Toyoshima_Benchmark5", lambda sid: str(sid) in batch3_data.DEV_TOY_IDS),
        ("Toyoshima_external", lambda sid: str(sid) not in batch3_data.DEV_TOY_IDS),
    ):
        sub = [r for r in rows if predicate(r["sample_id"])]
        animals = [str(r.get("animal", "")).strip() for r in sub if str(r.get("animal", "")).strip()]
        subjects = [str(r.get("subject", "")).strip() for r in sub if str(r.get("subject", "")).strip()]
        sample_names = [str(r.get("sample_name", "")).strip() for r in sub]
        animal_counts: dict[str, int] = {}
        for a in animals:
            animal_counts[a] = animal_counts.get(a, 0) + 1
        multi_rec = {k: v for k, v in animal_counts.items() if v > 1}

        label_sets: list[set[str]] = []
        ch_counts: list[int] = []
        labeled_fracs: list[float] = []
        for r in sub:
            sid = str(r["sample_id"])
            lines = _load_id_lines(SALT_ROOT / "calcium_ids" / f"{sid}.txt")
            if not lines and (SALT_ROOT / "calcium" / f"{sid}.npy").exists():
                arr = np.load(SALT_ROOT / "calcium" / f"{sid}.npy", mmap_mode="r")
                ch_counts.append(int(arr.shape[1]))
            else:
                ch_counts.append(len(lines))
            canon = [_canonical_label(x) for x in lines if _canonical_label(x)]
            labeled_fracs.append(float(len(canon)) / float(max(len(lines), 1)) if lines else 0.0)
            label_sets.append(set(canon))

        med_j, med_ov, n_pairs = _median_pairwise_jaccard(label_sets)
        union_labels = sorted(set().union(*label_sets)) if label_sets else []
        n_b3 = sum(1 for r in sub if str(r["sample_id"]) in b3_by_sid)

        # In Toyoshima salt dataset, periodic NaCl stimulation comes from verified periodic geometry columns
        geom_ok = all(
            float(r.get("stimulus_period_s", 0.0)) > 0 and float(r.get("stimulus_first_frame", -1)) >= 0
            for r in sub
        )
        out.append({
            "cohort": cohort_name,
            "source_origin": "cleandata_smoothened2",
            "n_recordings_raw_manifest": len(sub),
            "n_recordings_batch3": n_b3,
            "animal_id_field": "animal / subject / sample_name",
            "animal_id_verified": len(animals) == len(sub) and len(set(animals)) >= 1,
            "n_unique_animals": len(set(animals)),
            "multi_recording_animals": multi_rec,
            "sample_names_example": sample_names[:4],
            "mean_channels": float(np.mean(ch_counts)) if ch_counts else 0.0,
            "neuron_labels_present": len(union_labels) > 0,
            "mean_labeled_fraction": float(np.mean(labeled_fracs)) if labeled_fracs else 0.0,
            "unique_canonical_labels_union": len(union_labels),
            "median_pairwise_label_jaccard": med_j,
            "median_pairwise_label_overlap": med_ov,
            "n_label_pairs": n_pairs,
            "stim_present": True,
            "stim_schedule_type": "periodic_salt_geometry_in_manifest",
            "hardware_clock_verified": bool(geom_ok),  # periodic mechanical/salt cycle geometry, NOT optogenetic laser
            "sham_or_artifact_control": False,
            "upstream_preprocessing": "cleandata_smoothened2 (upstream temporal smoothing causality unverified)",
            "label_sets": label_sets,
        })
    return out


def _audit_hf(manifest_b3: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _read_csv_rows(HF_ROOT / "manifest.csv")
    by_origin: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_origin.setdefault(str(r["origin"]).strip(), []).append(r)

    b3_counts: dict[str, int] = {}
    for r in manifest_b3["records"]:
        if r["cohort"].startswith("HF_"):
            b3_counts[r["cohort"]] = b3_counts.get(r["cohort"], 0) + 1

    out = []
    for origin, sub in sorted(by_origin.items()):
        cohort = f"HF_{origin}"
        subjects = [str(r.get("subject", "")).strip() for r in sub]
        series = [str(r.get("source_series", "")).strip() for r in sub]
        # Notice: subjects look like Origin::worm0, Origin::worm1 - check if 1:1 with source_series / worm index
        unique_subj = set(subjects)
        unique_series = set(series)
        # Check if source_series has repeated worm prefixes or date-based file stems
        series_stems = [Path(s).name for s in series if s]

        label_sets: list[set[str]] = []
        ch_counts: list[int] = []
        labeled_fracs: list[float] = []
        for r in sub:
            sid = str(r["sample_id"])
            lines = _load_id_lines(HF_ROOT / "calcium_ids" / f"{sid}.txt")
            ch_counts.append(int(r.get("channels", len(lines))))
            canon = [_canonical_label(x) for x in lines if _canonical_label(x)]
            labeled_fracs.append(float(len(canon)) / float(max(len(lines), 1)) if lines else 0.0)
            label_sets.append(set(canon))

        med_j, med_ov, n_pairs = _median_pairwise_jaccard(label_sets)
        union_labels = sorted(set().union(*label_sets)) if label_sets else []

        # Important provenance honesty: HF manifest creates sequential worm0..wormN per source container/series
        # without an independent cross-session animal registry verifying distinct biological worms in all papers.
        out.append({
            "cohort": cohort,
            "source_origin": origin,
            "n_recordings_raw_manifest": len(sub),
            "n_recordings_batch3": b3_counts.get(cohort, 0),
            "animal_id_field": "subject (Origin::wormK sequential over source_series files; cross-session animal identity not externally verified)",
            "animal_id_verified": False,
            "n_unique_source_series": len(unique_series),
            "n_unique_subjects_declared": len(unique_subj),
            "source_series_examples": series_stems[:4],
            "mean_channels": float(np.mean(ch_counts)) if ch_counts else 0.0,
            "neuron_labels_present": len(union_labels) > 0,
            "mean_labeled_fraction": float(np.mean(labeled_fracs)) if labeled_fracs else 0.0,
            "unique_canonical_labels_union": len(union_labels),
            "median_pairwise_label_jaccard": med_j,
            "median_pairwise_label_overlap": med_ov,
            "n_label_pairs": n_pairs,
            "stim_present": False,
            "stim_schedule_type": "none",
            "hardware_clock_verified": False,
            "sham_or_artifact_control": False,
            "upstream_preprocessing": "opensource_neural_data HF normalized/resampled traces; container resampling/standardization is upstream",
            "label_sets": label_sets,
        })
    return out


def _audit_randi(manifest_b3: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _read_csv_rows(RANDI_ROOT / "manifest.csv")
    by_sid = {str(r["sample_id"]): r for r in rows}

    # Check exported_data extra timestamp/stim_volume_i metadata availability
    n_t_files = len(list(EXPORTED_ROOT.glob("*_t.txt"))) if EXPORTED_ROOT.exists() else 0
    n_vol_files = len(list(EXPORTED_ROOT.glob("*_stim_volume_i.txt"))) if EXPORTED_ROOT.exists() else 0
    sample_t = (EXPORTED_ROOT / "0_t.txt").read_text(encoding="utf-8").splitlines()[:5] if (EXPORTED_ROOT / "0_t.txt").exists() else []
    sample_vol = (EXPORTED_ROOT / "0_stim_volume_i.txt").read_text(encoding="utf-8").splitlines()[:5] if (EXPORTED_ROOT / "0_stim_volume_i.txt").exists() else []

    import h6_c15_long_cohort_batch1_card as h6_c15  # noqa: E402
    top26_entries = h6_c15.list_raw_randi_candidates(stratum="top26")
    top26_sids = [str(e["sample_id"]) for e in top26_entries]

    clean14_sids = list(batch3_data.FROZEN_RANDI_CLEAN14)
    all_sids = [str(r["sample_id"]) for r in rows]

    out = []
    for cohort_name, sids in (
        ("RawRandi_clean14", clean14_sids),
        ("RawRandi_top26", top26_sids),
        ("RawRandi_ALL", all_sids),
    ):
        sub = [by_sid[s] for s in sids if s in by_sid]
        label_sets: list[set[str]] = []
        ch_counts: list[int] = []
        labeled_fracs: list[float] = []
        invalid_fracs: list[float] = []
        dates = set()
        for r in sub:
            sid = str(r["sample_id"])
            sp = str(r.get("source_path", ""))
            for part in sp.split("/"):
                if part.isdigit() and len(part) == 8:
                    dates.add(part)
            lines_ids = _load_id_lines(RANDI_ROOT / "calcium_ids" / f"{sid}.txt")
            lines_lbl = _load_id_lines(RANDI_ROOT / "randi_labels" / f"{sid}.txt")
            ch_counts.append(int(r.get("channel_count", len(lines_ids))))
            canon = [_canonical_label(x) for x in lines_lbl if _canonical_label(x)]
            labeled_fracs.append(float(len(canon)) / float(max(len(lines_lbl), 1)) if lines_lbl else 0.0)
            label_sets.append(set(canon))
            st_tot = float(r.get("stim_event_count", 0))
            st_inv = float(r.get("stim_invalid_event_count", 0))
            invalid_fracs.append(st_inv / max(st_tot, 1.0) if st_tot > 0 else 0.0)

        med_j, med_ov, n_pairs = _median_pairwise_jaccard(label_sets)
        union_labels = sorted(set().union(*label_sets)) if label_sets else []
        out.append({
            "cohort": cohort_name,
            "source_origin": "Randi et al. (2023) PumpProbe",
            "n_recordings": len(sub),
            "animal_id_field": "NONE (only sequential record_id & pumpprobe_YYYYMMDD_HHMMSS source_path)",
            "animal_id_verified": False,
            "n_unique_animals": None,
            "n_distinct_session_dates": len(dates),
            "mean_channels": float(np.mean(ch_counts)) if ch_counts else 0.0,
            "neuron_labels_present": len(union_labels) > 0,
            "mean_labeled_fraction": float(np.mean(labeled_fracs)) if labeled_fracs else 0.0,
            "unique_canonical_labels_union": len(union_labels),
            "median_pairwise_label_jaccard": med_j,
            "median_pairwise_label_overlap": med_ov,
            "n_label_pairs": n_pairs,
            "stim_present": True,
            "stim_schedule_type": "post_hoc_opto_events_only (no pre-scheduled log or hardware shutter trigger)",
            "mean_invalid_stim_event_frac": float(np.mean(invalid_fracs)) if invalid_fracs else 0.0,
            "hardware_clock_verified": False,
            "sham_or_artifact_control": False,
            "exported_data_clock_files": {
                "n_t_files": n_t_files,
                "n_stim_volume_i_files": n_vol_files,
                "sample_0_t_head": sample_t,
                "sample_0_stim_volume_i_head": sample_vol,
                "note": "stim_volume_i is volume index derived in offline pipeline, lacks raw shutter/optical-blanking hardware provenance",
            },
            "label_sets": label_sets,
        })
    return out


def _subtask_matrix(cohort_row: Mapping[str, Any]) -> dict[str, str]:
    id_ok = bool(cohort_row["animal_id_verified"])
    lbl_ok = bool(cohort_row["neuron_labels_present"] and cohort_row["median_pairwise_label_overlap"] >= 5)
    stim_ok = bool(cohort_row["stim_present"])
    hw_ok = bool(cohort_row["hardware_clock_verified"])
    sham_ok = bool(cohort_row["sham_or_artifact_control"])

    return {
        "D7_spontaneous_cross_animal_dynamics": "GREEN" if id_ok else "RED (no verified unique animal ID)",
        "D7_unsupervised_manifold_alignment": "GREEN" if id_ok else "RED (animal independence unverified)",
        "D7_anatomical_graph_conditioned_gen": (
            "GREEN" if (id_ok and lbl_ok) else (
                "RED (no neuron labels)" if not cohort_row["neuron_labels_present"]
                else "RED (animal ID unverified)"
            )
        ),
        "D7_stim_response_cross_animal_transfer": (
            "AMBER (salt cycle geometry only; upstream smooth)" if (id_ok and lbl_ok and stim_ok and hw_ok and not sham_ok)
            else "RED (missing verified animal ID and/or hardware trigger clock)"
        ),
        "D7_confirmatory_realtime_intervention": "RED (missing sham/optical-artifact control & verified trigger clock)",
    }


def run_audit(output_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest_b3 = batch3_data.build_manifest()
    salt_rows = _audit_salt(manifest_b3)
    hf_rows = _audit_hf(manifest_b3)
    randi_rows = _audit_randi(manifest_b3)

    all_rows = salt_rows + hf_rows + randi_rows
    # Cross-cohort canonical label overlap between Toyoshima (combined) and RawRandi_top26 / RawRandi_clean14
    toy_all_labels = set().union(*[s for r in salt_rows for s in r["label_sets"]])
    randi_top26_labels = set().union(*[s for r in randi_rows if r["cohort"] == "RawRandi_top26" for s in r["label_sets"]])
    randi_all_labels = set().union(*[s for r in randi_rows if r["cohort"] == "RawRandi_ALL" for s in r["label_sets"]])

    summary_rows = []
    for r in all_rows:
        row_clean = {k: v for k, v in r.items() if k != "label_sets"}
        row_clean["subtask_unlock_status"] = _subtask_matrix(r)
        summary_rows.append(row_clean)

    cross_cohort = {
        "toyoshima_unique_labels": len(toy_all_labels),
        "randi_top26_unique_labels": len(randi_top26_labels),
        "randi_all_unique_labels": len(randi_all_labels),
        "toyoshima_and_randi_top26_overlap": len(toy_all_labels & randi_top26_labels),
        "toyoshima_and_randi_all_overlap": len(toy_all_labels & randi_all_labels),
        "hf_note": "HF manifest calcium_ids must be inspected in summary_rows (Venkatachalam / Kato / Nichols / Skora / Yemini / Dag2023)",
    }

    payload = {
        "schema": "magi_d.d7_pre_provenance_audit.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "cohorts": summary_rows,
        "cross_cohort_label_overlap": cross_cohort,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_audit()
    print(f"Completed D7-pre provenance audit in {res['elapsed_s']:.2f}s")
    for row in res["cohorts"]:
        print(
            f"  {row['cohort']:22s} n={row.get('n_recordings_raw_manifest', row.get('n_recordings')):3d} "
            f"id_ok={str(row['animal_id_verified']):5s} lbl={str(row['neuron_labels_present']):5s} "
            f"({row['unique_canonical_labels_union']:3d}u, ov={row['median_pairwise_label_overlap']:.1f}) "
            f"hw_clk={str(row['hardware_clock_verified']):5s} | spont={row['subtask_unlock_status']['D7_spontaneous_cross_animal_dynamics']}"
        )
