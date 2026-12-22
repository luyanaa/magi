"""Extract & seal 3-phase 250ms count panels for 6 unseen IBL external mice (etgi_v2_ext1).

Reuses read-only M3 sidecars (offline_GETs=0) and exact whitelisted IBLClient Range GETs
matching p1_external_mouse_replication.py (42 GETs, 113,434,412 bytes total).
Verifies bit-exact Phase 0 counts_sha256 against archived P1 External Mouse Replication cells,
checks AP gates on all 3 phases, enforces 250ms -> 1000ms conservation == 0,
and fixes fit-only deterministic unit order (default_rng(888001), sum(Y_fit_T110) >= 20).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m0_ibl as m0
from experiments.magi_hg_round import m0_ibl_ranges as ranges
from experiments.magi_hg_round import m0_ibl_sources as src
from experiments.magi_hg_round import m1_ibl_temporal as temporal
from experiments.magi_hg_round import m2_ibl_v3_replay as replay
from experiments.magi_hg_round import m3_ibl_short_assay as assay
from experiments.magi_hg_round import m3_ibl_short_replication as m3
from experiments.magi_hg_round import p1_external_mouse_replication as p1e

OUT_DIR = ROOT / "artifacts/magi_hg/etgi_v2_ext1"
MANIFEST_PATH = OUT_DIR / "manifest.json"
MANIFEST_SCHEMA = "magi_hg.etgi_v2.ext1.manifest.v1"

ACTIVE_FIT_MIN_SPIKES = 20
FIT_T110_START_BIN = 280  # phase0[280:720] = 440 bins = 110 s, exact +60 s gap to phase1
UNIT_PERM_SEED = 888001
EXPECTED_TOTAL_GETS = 42
EXPECTED_TOTAL_BYTES = 113434412


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    raw = (json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _extract_one(animal: str, proto: dict[str, Any]) -> dict[str, Any]:
    refs = proto["reference_artifacts"]
    split = contract.pinned_json({"path": p1e.M3_SPLIT, "sha256": refs[p1e.M3_SPLIT]})
    results = contract.pinned_json({"path": p1e.M3_RESULTS, "sha256": refs[p1e.M3_RESULTS]})
    m3cfg = contract.pinned_json({"path": p1e.M3_PROTOCOL, "sha256": refs[p1e.M3_PROTOCOL]})

    assert split.get("subjects") == list(p1e.ANIMALS)
    assert not (set(p1e.ANIMALS) & set(p1e.PANEL_7))
    row = next(r for r in split["screened"] if r["subject"] == animal)
    mrow = next(a for a in results["animals"] if a["subject"] == animal)
    target, meta = row["selected"], row["footer"]
    assert row["disposition"] == "eligible" and target.get("eligible") is True
    assert mrow.get("engineering_pass") is True

    windows_all = [[int(w[0]), int(w[1])] for w in target["windows_s_half_open"]]
    assert len(windows_all) == 3
    gap01 = float(windows_all[1][0] - windows_all[0][1])
    gap02 = float(windows_all[2][0] - windows_all[0][1])
    assert gap01 == 60.0 and gap02 == 240.0, f"Unexpected gaps for {animal}: {gap01}, {gap02}"

    base, exposure = m3.materials(m3cfg)
    assert split.get("excluded_identities") == exposure
    metadata = m3.metadata_receipts(split)
    old, allowed = m3.range_plan(row, m3cfg, base["sources"]["bucket"], metadata)
    assert len(allowed) == int(proto["animals"][animal]["n_allowed_requests"])
    assert p1e.M3_CACHE.is_dir() and not p1e.M3_CACHE.is_symlink()
    assert not p1e.EVENT_CACHE.is_symlink()
    p1e.EVENT_CACHE.mkdir(mode=0o700, exist_ok=True)

    offline = src.PublicSources(
        p1e.M3_CACHE, base["sources"]["bucket"],
        {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1},
    )
    client = m3.IBLClient(
        p1e.EVENT_CACHE, base, m3cfg["transport"],
        len(allowed), int(target["projected_bytes"]), allowed=allowed,
    )
    files = replay._sidecar_files(row, offline)
    bpod = replay._clock_recheck(row, m3cfg, base, files)
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    asset = src.Asset(**row["asset"])
    gate = base["clock_gate"]
    caps, enroll = m3cfg["transport"], m3cfg["enrollment"]
    followup = {
        "row_groups_per_window": target["row_groups_per_window"],
        "sorted_projected_bytes": target["projected_bytes"],
        "max_sorted_projected_bytes": caps["max_projected_bytes_per_target"],
    }
    policy = {
        "max_sorted_range_bytes": caps["max_sort_logical_object_bytes"],
        "max_footer_bytes": caps["max_footer_bytes"],
    }
    with TemporaryFile(dir=p1e.EVENT_CACHE) as spool:
        view = ranges.SpikeProjection(client, asset, spool, policy, meta["sha256"], meta["upper_bytes"])
        assert [r["purpose"] for r in client.ledger] == list(m3.META)
        assert all(r == old[r["purpose"]] for r in client.ledger)
        groups = temporal._plan_groups(view, windows_all, followup)
        expected = replay._check_ranges(view, meta, groups, target, caps, asset)
        replay._fetch_ranges(view, client, expected, asset)
        assert client.bytes_received == target["projected_bytes"]
        assert len(client.ledger) == len(allowed)
        loaded = replay._load_events(view, groups)

    assert offline.request_count == 0
    phases = []
    for window, g in zip(windows_all, groups, strict=True):
        t, _, c, ap = replay._clip_phase(loaded, g, window, gate, fs, knots, row["ap_anchor_span_s"])
        assert ap["ap_pass"] is True
        phases.append({"span": window, "times": t, "clusters": c, "ap": ap})

    panel_replay, support_replay = replay.fit_panel(
        phases[0]["clusters"], row["qualified_units"],
        enroll["regions"], enroll["units_per_region"], enroll["fit_min_spikes_per_unit"],
    )
    assert panel_replay == proto["animals"][animal]["panel"]
    assert support_replay == proto["animals"][animal]["fit_support"]
    assert panel_replay == mrow["panel"] and support_replay == mrow["fit_support"]
    flat_panel = [int(u) for u in panel_replay[0]] + [int(u) for u in panel_replay[1]]
    unit_regions = ["Isocortex"] * 20 + ["TH"] * 20
    assert len(flat_panel) == 40 and len(set(flat_panel)) == 40

    # Bit-exact Phase 0 verification against archived P1 External Mouse Replication cell
    p1_cell_path = ROOT / p1e.CELL_DIR / f"{animal}_external_mouse_replication_cell.json"
    p1_cell = json.loads(p1_cell_path.read_text(encoding="utf-8"))
    p1_cell_sha = _sha_file(p1_cell_path)

    phase_arts: dict[str, Any] = {}
    phase_arrays: dict[int, np.ndarray] = {}
    for pi in range(3):
        bins = assay.bin_panel(phases[pi]["times"], phases[pi]["clusters"], flat_panel, phases[pi]["span"])
        quarter = np.asarray(bins.quarter, dtype=np.int64)
        coarse = np.asarray(bins.coarse, dtype=np.int64)
        assert quarter.shape == (720, 40) and coarse.shape == (180, 40)
        assert int(np.abs(quarter.reshape(180, 4, 40).sum(axis=1) - coarse).max()) == 0
        if pi == 0:
            q_sha_i64 = _sha_bytes(np.ascontiguousarray(quarter.astype("<i8")).tobytes())
            assert q_sha_i64 == p1_cell["source"]["counts_sha256"], f"Phase 0 SHA mismatch vs P1 cell for {animal}"
        q_i32 = quarter.astype(np.int32)
        assert np.array_equal(q_i32.astype(np.int64), quarter)
        out_path = OUT_DIR / f"{animal}_phase{pi}_counts.npy"
        np.save(out_path, q_i32, allow_pickle=False)
        rel_path = f"artifacts/magi_hg/etgi_v2_ext1/{animal}_phase{pi}_counts.npy"
        phase_arrays[pi] = q_i32
        phase_arts[f"phase{pi}"] = {
            "path": rel_path,
            "sha256": _sha_file(out_path),
            "shape": [720, 40],
            "dtype": "int32",
            "sum": int(q_i32.sum()),
            "window_s_half_open": windows_all[pi],
            "ap_pass": True,
            "conservation_diff": 0,
        }

    # Fit-only deterministic unit order (zero peeking at Phase 1 / Phase 2)
    y_fit_110 = phase_arrays[0][FIT_T110_START_BIN:720]
    assert y_fit_110.shape == (440, 40)
    col_sums_110 = y_fit_110.sum(axis=0)
    perm = np.random.default_rng(UNIT_PERM_SEED).permutation(40).tolist()
    ord_active = [int(i) for i in perm if int(col_sums_110[i]) >= ACTIVE_FIT_MIN_SPIKES]
    assert len(ord_active) >= 16, f"Fewer than 16 active units in Y_fit_T110 for {animal}: {len(ord_active)}"
    cols_8 = ord_active[:8]
    cols_16 = ord_active[:16]
    assert cols_16[:8] == cols_8

    return {
        "subject": animal,
        "eid": row["eid"],
        "pid": row["pid"],
        "lab": row["lab"],
        "bpod_pass": bool(bpod["bpod_pass"]),
        "disjoint_7_panel": True,
        "phase0_p1_bitwise_match": True,
        "p1_cell_path": f"{p1e.CELL_DIR}/{animal}_external_mouse_replication_cell.json",
        "p1_cell_sha256": p1_cell_sha,
        "p1_phase0_counts_sha256": p1_cell["source"]["counts_sha256"],
        "fit_T110_window_s_half_open": [float(windows_all[0][0] + 70), float(windows_all[0][1])],
        "gap01_s": gap01,
        "gap02_s": gap02,
        "cluster_ids": flat_panel,
        "unit_regions": unit_regions,
        "fit_T110_unit_sums": [int(x) for x in col_sums_110],
        "nested_active_cols": ord_active,
        "n_active_T110": int(len(ord_active)),
        "cols_8": cols_8,
        "cols_16": cols_16,
        "cluster_ids_8": [flat_panel[i] for i in cols_8],
        "cluster_ids_16": [flat_panel[i] for i in cols_16],
        "regions_8": [unit_regions[i] for i in cols_8],
        "regions_16": [unit_regions[i] for i in cols_16],
        "transport": {
            "GETs": int(client.request_count),
            "bytes": int(client.bytes_received),
            "offline_GETs": int(offline.request_count),
            "n_ledger": int(len(client.ledger)),
            "n_allowed": int(len(allowed)),
        },
        "artifacts": phase_arts,
    }


def main() -> None:
    if MANIFEST_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing sealed manifest: {MANIFEST_PATH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proto = json.loads((ROOT / p1e.PROTOCOL_PATH).read_text(encoding="utf-8"))
    assert _sha_file(ROOT / p1e.PROTOCOL_PATH) == p1e.PROTOCOL_SHA256

    animals_out: dict[str, Any] = {}
    tot_gets = 0
    tot_bytes = 0
    for an in p1e.ANIMALS:
        print(f"Extracting {an} ...", flush=True)
        info = _extract_one(an, proto)
        animals_out[an] = info
        tot_gets += info["transport"]["GETs"]
        tot_bytes += info["transport"]["bytes"]
        print(
            f"  [OK] {an:12s} lab={info['lab']:18s} GETs={info['transport']['GETs']} "
            f"bytes={info['transport']['bytes']:,} active_T110={info['n_active_T110']}/40 "
            f"gap01={info['gap01_s']}s gap02={info['gap02_s']}s p0_match=True",
            flush=True,
        )

    assert tot_gets == EXPECTED_TOTAL_GETS, f"GET mismatch: {tot_gets} != {EXPECTED_TOTAL_GETS}"
    assert tot_bytes == EXPECTED_TOTAL_BYTES, f"Byte mismatch: {tot_bytes} != {EXPECTED_TOTAL_BYTES}"

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "scope_note": (
            "Independent-animal confirmation within the SAME public IBL Brain-Wide Map release "
            "(zero overlap with 7-mouse dev cohort and M3 excluded animals; NOT a new laboratory "
            "or newly acquired cohort). Phase 0 counts match P1 External Mouse Replication cells bit-for-bit."
        ),
        "p1_external_protocol_path": p1e.PROTOCOL_PATH,
        "p1_external_protocol_sha256": p1e.PROTOCOL_SHA256,
        "unit_perm_seed": UNIT_PERM_SEED,
        "active_fit_min_spikes": ACTIVE_FIT_MIN_SPIKES,
        "fit_T110_start_bin": FIT_T110_START_BIN,
        "animals_order": list(p1e.ANIMALS),
        "transport_totals": {
            "GETs": int(tot_gets),
            "bytes": int(tot_bytes),
            "offline_GETs": 0,
        },
        "animals": animals_out,
    }
    _write_json_atomic(MANIFEST_PATH, manifest)
    msha = _sha_file(MANIFEST_PATH)
    print(f"EXT1_MANIFEST_SHA256={msha}", flush=True)
    print(f"TOTAL GETs={tot_gets} bytes={tot_bytes:,} n_animals={len(animals_out)} n_npy={len(animals_out)*3}", flush=True)


if __name__ == "__main__":
    main()
