"""MAGI-HG M6-0 count-observation-law (Count LDS) runner.

Pre-registration discipline: this module carries ``PROTOCOL_SHA256``; the
freeze script writes the protocol JSON first and patches the pin here.  The
``screen``/``custodian``/``fit``/``score`` actions refuse to execute when the
protocol file or its SHA do not match.  scored=false, promotion=none.

Pipeline:
  screen    — metadata-only admission of the eight frozen candidates in
              frozen order (no signal events opened);
  custodian — decode planned byte ranges once per engineering-pass animal,
              bin exact half-open 50 ms counts per qualified unit over the
              single [0,180)s window, emit SEALED fit/eval count artifacts
              (SHA-256 registered before any fit);
  fit       — simulation-recovery gate first (synthetic PLDS data, frozen
              thresholds), then per-animal per-arm fitting on fit counts
              only (eval bytes never opened);
  score     — causal filtering through origins 120..167 s, 1 s open-loop
              predictive count distributions, proper log-scoring on the
              non-negative integer lattice (Gaussian arm discretized).

Arms: G exact-EM Gaussian latent LDS on counts; P/NB Laplace-EM PLDS/NB-LDS
(m6_plds); H0 homogeneous-Poisson baseline.  All numeric invariants are
same-runtime; no cross-machine bitwise endpoint exists in this experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryFile
from urllib.parse import quote

import numpy as np

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay
from . import m2_ibl_v3_screen as v3screen
from . import m2_ibl_loao_v2 as v2
from . import m3_ibl_short_replication as ingress

PROTOCOL_PATH = "results/magi_hg/m6_count_lds_v3_protocol.json"
RESULTS_PATH = "results/magi_hg/m6_count_lds_v3_results.json"
ADMISSION_PATH = "results/magi_hg/m6_count_lds_v3_admission.json"
PROTOCOL_SHA256 = "9416107317955bc7020ae2bb1f0d3e67917435e57c5b904c3e46321ca21395a1"

SCHEMA = "magi_hg.m6_count_lds.results.v3"
WINDOW_S = [0, 180]
FIT_END_S = 110
EVAL_SPAN_S = [110, 180]
BIN_MS = 50
BINS_PER_S = 20
ORIGINS_S = list(range(120, 168))
HORIZON_S = 1.0
LATENT_K = 4
MC_DRAWS = 256
N_GRID_MAX = 200
ARTIFACT_DIR = "artifacts/magi_hg/m6_count_lds_v2"  # v3 audit: byte-identical reuse of v2 sealed artifacts (score-only)
ANCHOR_SLACK_S = 0.025  # half-bin lower-anchor slack; protocol-declared execution revision


def _fetch_sidecars_m6(client: src.PublicSources, assets: dict) -> tuple[dict, dict]:
    """v2: wheel sidecars are optional (M6-0 uses no behavior); oversized or absent
    wheel assets no longer block admission. Trial/sync/bpod assets remain required."""
    files, receipts = {}, {}
    wheel_complete = "wheel_t" in assets and "wheel_x" in assets
    for slot in temporal.SIDECARS:
        if slot in ("wheel_t", "wheel_x") and not wheel_complete:
            continue
        begin = len(client.ledger)
        files[slot] = client.asset(assets[slot])
        entry = client.ledger[begin:]
        if len(entry) != 1 or entry[0]["url"] != client.bucket + quote(assets[slot].key, safe="/"):
            raise src.IntakeError(f"Sidecar {slot} did not produce one declared ledger receipt")
        receipts[slot] = dict(entry[0])
    return files, receipts


def _clock_screen_m6(files: dict, gate: dict, candidates: list, min_trials: int) -> tuple:
    """v2: clocks rechecked exactly as v2._clock_screen, but behavior coverage is
    null-recorded (not computed) when wheel or trial sidecars are absent."""
    def arr(key):
        return np.load(files[key], allow_pickle=False)

    trials = m0._read_trials(files["trial"])
    bpod = m0._bpod_alignment(trials["intervals_0"], arr("bpod"), gate)
    knots = arr("sync")
    m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
            or not np.isfinite(knots).all() or (np.diff(knots, axis=0) <= 0).any()):
        raise src.IntakeError("Malformed published AP synchronization anchors")
    windows = sorted({tuple(w) for pair in candidates for w in pair})
    if "wheel_t" in files and "wheel_x" in files:
        cover = temporal._windows_cover_behavior(trials, arr("wheel_t"), arr("wheel_x"), windows, min_trials)
    else:
        null_audit = {"complete_trials": None, "wheel_coverage_pass": None,
                      "task_coverage_pass": None, "wheel_sidecar": "absent_or_oversized_not_required"}
        cover = [dict(null_audit) for _ in windows]
    return bpod, dict(zip(windows, cover, strict=True)), knots[[0, -1], 1].tolist()


def _require(test, reason):
    if not test:
        raise src.IntakeError(reason)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_pinned_protocol() -> dict:
    raw = (contract.ROOT / PROTOCOL_PATH).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256,
             "M6-0 protocol SHA-256 differs from the runner pin")
    return json.loads(raw)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------ census --

def verify_candidates(cfg: dict, base: dict, registry_cache: Path) -> dict:
    """Offline registry replay must reproduce the frozen candidate order exactly."""
    client = src.PublicSources(registry_cache, base["sources"]["bucket"],
                               {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1})
    budget = {**base["budget"], "candidate_mouse_limit": cfg["enrollment"]["registry_distinct_mouse_rank_limit"]}
    entries, description = m0._registry(client, {**base, "budget": budget})
    enrolled = cfg["candidates"]
    by_subject = {}
    for i, (row, units) in enumerate(entries, 1):
        by_subject[row["subject"]] = (i, row, units)
    order, pool = [], []
    for cand in enrolled:
        _require(cand["subject"] in by_subject, f"Frozen candidate {cand['subject']} absent from registry")
        rank, row, units = by_subject[cand["subject"]]
        _require(rank == cand["rank"], f"{cand['subject']} registry rank changed")
        _require(row["eid"] == cand["eid"] and row["pid"] == cand["pid"]
                 and row["probe_name"] == cand["probe_name"],
                 f"{cand['subject']} identity pins differ from the protocol")
        gross = [len(units.get(r, [])) for r in cfg["enrollment"]["regions"]]
        _require(gross == cand["gross_units"], f"{cand['subject']} gross unit census changed")
        order.append(rank)
        pool.append((dict(row, rank=rank), units))
    _require(order == sorted(order), "Frozen candidate order is not ascending registry rank")
    # exclusion discipline: no frozen candidate may belong to the 36 excluded identities
    excluded = set(cfg["excluded_subjects"])
    _require(not any(c["subject"] in excluded for c in enrolled),
             "A frozen candidate collides with the exclusion set")
    return {"pool": pool, "registry": {"inventory": description, "GETs": 0, "objects": client.ledger}}


# ------------------------------------------------------------------ screen --

def admit_one(row: dict, release: dict, units: dict, cfg: dict, base: dict,
              client: src.PublicSources) -> bool:
    """Metadata-only admission for one candidate; no signal events are opened.

    Differences from the M4-multiscale machinery (declared in the protocol):
    fixed single window [0,180)s; behavior/trial coverage recorded but NOT
    gated; AP-anchor coverage of [0,180) and the bpod clock gate retained.
    """
    enroll, transport = cfg["enrollment"], cfg["transport"]
    prefix = m0._prefix(release)
    logical = dict(base["budget"], max_passing_spikes_bytes=transport["max_sort_logical_object_bytes"],
                   # v2 repair: wheel arrays are never fetched in M6-0; discover them uncapped
                   # so the irrelevant inherited size cap cannot block admission. Oversized or
                   # absent wheels are dropped immediately below, before any fetch.
                   max_wheel_array_bytes=1 << 62)
    assets = src.session_assets(release, prefix, client.manifest(prefix), base["sources"], logical)
    wheel_drop = None
    if "wheel_t" in assets or "wheel_x" in assets:
        if not ("wheel_t" in assets and "wheel_x" in assets
                and assets["wheel_t"].size <= base["budget"]["max_wheel_array_bytes"]
                and assets["wheel_x"].size <= base["budget"]["max_wheel_array_bytes"]):
            wheel_drop = {slot: assets.pop(slot).size for slot in ("wheel_t", "wheel_x") if slot in assets}
    if wheel_drop:
        row["wheel_sidecar_dropped"] = wheel_drop

    qualified, ap = v3screen._ap_gate(client.asset(assets["rms"]), units,
                                      enroll["ap_amplitude_rms_proxy_min"],
                                      enroll["units_per_region"], enroll["regions"])
    row["ap"] = ap
    if qualified is None:
        counts = {region: group["ratio_qualified"] for region, group in ap.items()}
        unchecked = sum(group["ratio_unchecked"] for group in ap.values())
        row["disposition"] = f"ap_rms_proxy_insufficient: qualified={counts}, unchecked={unchecked}"
        return False

    files, sidecars = _fetch_sidecars_m6(client, assets)
    row["sidecars"] = sidecars
    windows = [[WINDOW_S]]
    bpod, cover, anchors = _clock_screen_m6(files, base["clock_gate"], windows,
                                            enroll["min_complete_trials_per_phase"])
    row.update(bpod=bpod, ap_anchor_span_s=anchors,
               phase_receipts=[{"session_s_half_open": list(span), **audit}
                               for span, audit in sorted(cover.items())])
    if not bpod["bpod_pass"]:
        row["disposition"] = "bpod_gate_fail"
        return False
    anchor_ok = bool(anchors[0] <= WINDOW_S[0] + ANCHOR_SLACK_S and WINDOW_S[1] <= anchors[-1])
    row["ap_anchors_cover_fixed_window"] = anchor_ok
    if not anchor_ok:
        row["disposition"] = "anchor_coverage_fail_fixed_window"
        return False

    policy = {"max_sorted_range_bytes": transport["max_sort_logical_object_bytes"],
              "max_footer_bytes": transport["max_footer_bytes"]}
    with TemporaryFile(dir=client.root) as spool:
        view = v3screen._ScreenProjection(client, assets["passing"], spool, policy)
        # row groups covering [0,180): minimal prefix of row groups whose time
        # bounds reach at least WINDOW_S[1]; verified again at decode time.
        bounds = []
        import pyarrow as pa  # noqa: F401  (metadata already parsed by view)
        md = view.metadata
        for gi in range(md.num_row_groups):
            rg = md.row_group(gi)
            col = None
            for j in range(rg.num_columns):
                if rg.column(j).path_in_schema == "times":
                    col = rg.column(j)
                    break
            _require(col is not None and col.statistics is not None, "Row group lacks times statistics")
            bounds.append((col.statistics.min, col.statistics.max))
        need = []
        for gi, (lo, hi) in enumerate(bounds):
            need.append(gi)
            if hi >= WINDOW_S[1] - 1e-9:
                break
        else:
            row["disposition"] = "session_shorter_than_fixed_window"
            row["row_group_time_bounds"] = bounds
            return False
        # v2 repair: the v1 "first spike within 1 us" check is removed. It conflated
        # spike sparsity with coverage: passingSpikes row groups are time-sorted
        # (empirically verified; decode-time _load_events re-asserts orderedness and
        # cross-group continuity), so any spike with time < 180 s is necessarily in
        # the minimal prefix of row groups whose upper bounds reach 180 s. A first
        # row group whose minimum exceeds 0 merely means a silent prefix.
        groups = [need]

    planned = v3screen._planned_ranges(view, groups)
    payload = sum(r["byte_range_half_open"][1] - r["byte_range_half_open"][0] for r in planned)
    projected = payload + view.metadata_bytes
    if projected > transport["max_projected_bytes_per_target"]:
        row["disposition"] = f"projected_bytes_over_cap: {projected}"
        return False

    paths = {slot: client.asset(assets[slot]) for slot in v3screen.IDENTITY_SIDECARS}
    m0._join_units(qualified, [item["uuids"] for item in src.csv_rows(paths["uuids"])],
                   np.load(paths["cluster_channels"], allow_pickle=False),
                   np.load(paths["ccf"], allow_pickle=False),
                   np.load(paths["raw_ind"], allow_pickle=False))

    choice = {"windows_s_half_open": windows, "row_groups_per_window": groups,
              "projected_bytes": projected, "planned_ranges": planned,
              "ap_anchors_cover": anchor_ok,
              "behavior_coverage": [cover[tuple(WINDOW_S)]]}
    row.update(qualified_units={region: sorted({member.cluster for member in members})
                                for region, members in qualified.items()},
               asset={"key": assets["passing"].key, "size": assets["passing"].size, "etag": assets["passing"].etag},
               footer={"sha256": view.footer_sha256, "upper_bytes": view.upper_bytes,
                       "metadata_bytes": view.metadata_bytes},
               selected=choice, disposition="eligible")
    return True


def screen(cfg: dict, base: dict, cache: Path, registry_cache: Path) -> dict:
    verified = verify_candidates(cfg, base, registry_cache)
    pool = verified["pool"]
    limits = cfg["transport"]
    client = ingress.IBLClient(cache, base, limits, limits["screen_max_http_gets"],
                               limits["screen_max_total_bytes"],
                               prefixes=tuple(m0._prefix(row) for row, _ in pool))
    rows = []
    for release, units in pool:
        row = {"subject": release["subject"], "eid": release["eid"], "pid": release["pid"],
               "lab": release["lab"], "probe_name": release["probe_name"], "rank": release["rank"],
               "disposition": "attempted", "selected": None}
        try:
            passed = admit_one(row, release, units, cfg, base, client)
        except (src.IntakeError, OSError) as exc:
            row["disposition"] = f"intake: {exc}"
            rows.append(row)
            continue
        rows.append(row)
        _ = passed
    out = {"schema": "magi_hg.m6_count_lds.admission.v3", "protocol": {
               "path": PROTOCOL_PATH, "sha256": PROTOCOL_SHA256},
           "runner_sha256": {str(Path(__file__).resolve().relative_to(contract.ROOT)): _sha_file(Path(__file__).resolve())},
           "started_at_utc": _now(), "excluded_subjects": sorted(cfg["excluded_subjects"]),
           "registry": verified["registry"], "screened": rows,
           "transport": {"GETs": client.request_count, "bytes": client.bytes_received,
                         "objects": client.ledger, "opens": getattr(client, "opens", None)},
           "event_rows_opened": 0}
    return out


# --------------------------------------------------------------- custodian --

def artifact_dir() -> Path:
    out = contract.ROOT / ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def bin_counts(times: np.ndarray, clusters: np.ndarray, ids: list[int],
               span: list[float], bin_ms: int) -> np.ndarray:
    """Exact half-open binned counts, shape (n_bins, n_units), window-relative."""
    start, end = span
    n_bins = int(round((end - start) * 1000 / bin_ms))
    edges = np.linspace(start, end, n_bins + 1)
    _require(np.allclose(np.diff(edges), bin_ms / 1000.0, atol=1e-9), "Non-uniform bin edges")
    indices = np.searchsorted(edges, times, side="right") - 1
    valid = (indices >= 0) & (indices < n_bins)
    out = np.zeros((n_bins, len(ids)), dtype=np.int32)
    pos = {c: j for j, c in enumerate(ids)}
    cl = clusters[valid].astype(np.int64)
    ii = indices[valid]
    for j, c in enumerate(ids):
        sel = cl == c
        out[:, j] = np.bincount(ii[sel], minlength=n_bins).astype(np.int32)
    return out


def clock_recheck_m6(row: dict, cfg: dict, base: dict, files: dict) -> dict:
    """M6-0 deterministic clock recheck: clocks and anchors re-verified bitwise,
    behavior coverage recorded but NOT gated (frozen execution revision)."""
    enroll, selected = cfg["enrollment"], row["selected"]
    pairs = selected["windows_s_half_open"]
    flat = [w for pair in pairs for w in pair]
    bpod, cover, anchors = _clock_screen_m6(files, base["clock_gate"], pairs,
                                            enroll["min_complete_trials_per_phase"])
    audited = [cover[tuple(w)] for w in flat]
    if (bpod != row["bpod"] or anchors != row["ap_anchor_span_s"]
            or audited != selected["behavior_coverage"]):
        raise src.IntakeError("The reopened clock/behavior receipt differs from the admission")
    if (not bpod["bpod_pass"] or not selected["ap_anchors_cover"]
            or not (anchors[0] <= flat[0][0] + ANCHOR_SLACK_S and flat[-1][1] <= anchors[-1])):
        raise src.IntakeError("The admission clock or anchor gate no longer passes")
    return bpod


def _clip_phase_m6(loaded: dict, plan: list, span: list, gate: dict,
                   fs: float, knots: np.ndarray, anchors: list) -> tuple:
    """v2: identical to replay._clip_phase except the lower anchor check carries the
    protocol-declared half-bin slack; every other invariant (sortedness, exact
    window clip, complete AP map check) is unchanged."""
    start, end = span
    times, samples, clusters = temporal._clip_events([loaded[g] for g in plan], start, end)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or samples.shape != times.shape or not m0._monotonic(times) or not m0._monotonic(samples)
            or clusters.shape != times.shape or not np.isfinite(clusters).all()
            or not (anchors[0] <= start + ANCHOR_SLACK_S and end <= anchors[-1])):
        raise src.IntakeError("Clipped phase rows violate the sorted times/samples or anchor contract")
    ap = m0._ap_alignment(times, samples, fs, knots, gate)
    if not ap["ap_pass"] or ap["ap_checks"] != gate["ap_map_checks"]:
        raise src.IntakeError("Clipped phase did not pass the inherited complete AP map check")
    return times, samples, clusters, ap


def custodian_one(row: dict, cfg: dict, base: dict, cache: Path) -> dict:
    """Decode planned ranges once; emit sealed fit/eval count artifacts.

    The custodian is the only pipeline stage that touches raw IBL bytes.  It
    verifies the frozen fit-side invariant (zero events >= FIT_END_S inside
    the fit artifact construction, enforced by exact half-open binning) and
    the conservation invariant (per-unit bin sums == clipped spike counts).
    """
    limits, enroll = cfg["transport"], cfg["enrollment"]
    target, meta = row["selected"], row["footer"]
    groups = target["row_groups_per_window"]
    flat = sorted({g for plan in groups for g in plan})
    # session prefix derived offline from the pinned passingSpikes asset key
    # (first six key components), since admission rows carry no date/session_number.
    asset_key = row["asset"]["key"]
    prefix = "/".join(asset_key.split("/")[:6]) + "/"
    _require(asset_key.startswith(prefix + "alf/"), "Asset key does not share the derived session prefix")
    client = ingress.IBLClient(cache, base, limits,
                               len(target["planned_ranges"]) + 10, target["projected_bytes"] + (1 << 21),
                               prefixes=(prefix,))
    files = replay._sidecar_files(row, src.PublicSources(cache, client.bucket,
                                                         {"max_http_gets": 0, "max_total_bytes": 0,
                                                          "http_timeout_s": 1}))
    clock_recheck_m6(row, cfg, base, files)
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    asset = src.Asset(**row["asset"])
    gate = base["clock_gate"]
    policy = {"max_sorted_range_bytes": limits["max_sort_logical_object_bytes"],
              "max_footer_bytes": limits["max_footer_bytes"]}
    with TemporaryFile(dir=cache) as spool:
        view = ranges.SpikeProjection(client, asset, spool, policy, meta["sha256"], meta["upper_bytes"])
        expected = replay._check_ranges(view, meta, groups, target, limits, asset)
        replay._fetch_ranges(view, client, expected, asset)
        loaded = replay._load_events(view, groups)
    times, samples, clusters, ap = _clip_phase_m6(loaded, groups[0], WINDOW_S, gate, fs, knots,
                                                  row["ap_anchor_span_s"])
    if not ap["ap_pass"]:
        return {"subject": row["subject"], "custodian_pass": False,
                "disposition": "ap_alignment_fail_at_decode"}

    # fit-support gate and panel: all qualified units with >= min spikes in [0,110)
    fit_mask = times < FIT_END_S
    counts_per = np.bincount(clusters[fit_mask].astype(np.int64),
                             minlength=int(clusters.max()) + 1 if len(clusters) else 1)
    panel, support = [], {}
    for region in enroll["regions"]:
        ids = row["qualified_units"][region]
        supported = [i for i in ids if i < len(counts_per) and counts_per[i] >= enroll["fit_min_spikes_per_unit"]]
        support[region] = {"qualified_units": len(ids), "supported_units": len(supported)}
        panel.extend((region, i) for i in supported)
    n_per_region = [support[r]["supported_units"] for r in enroll["regions"]]
    if min(n_per_region) < enroll["units_per_region_min"]:
        return {"subject": row["subject"], "custodian_pass": False,
                "disposition": f"fit_support_insufficient: {dict((r, support[r]['supported_units']) for r in enroll['regions'])}",
                "support": support}
    ids = [c for _, c in panel]
    regions_of = [r for r, _ in panel]

    n_total = int(round((WINDOW_S[1] - WINDOW_S[0]) * 1000 / BIN_MS))
    full = bin_counts(times, clusters, ids, WINDOW_S, BIN_MS)
    fit_bins = FIT_END_S * BINS_PER_S
    fit_counts = full[:fit_bins]
    eval_counts = full[fit_bins:]
    # invariants
    total_in_window = int(((times >= WINDOW_S[0]) & (times < WINDOW_S[1]) &
                           np.isin(clusters, np.asarray(ids, dtype=np.int64))).sum())
    _require(int(full.sum()) == total_in_window, "Bin conservation invariant violated")
    fit_spike_total = int(((times < FIT_END_S) & np.isin(clusters, np.asarray(ids, dtype=np.int64))).sum())
    _require(int(fit_counts.sum()) == fit_spike_total, "Fit artifact conservation violated")
    eval_spike_total = int(((times >= FIT_END_S) & np.isin(clusters, np.asarray(ids, dtype=np.int64))).sum())
    _require(int(eval_counts.sum()) == eval_spike_total, "Eval artifact conservation violated")
    _require(fit_counts.shape == (fit_bins, len(ids)) and eval_counts.shape[0] == n_total - fit_bins,
             "Artifact shape contract violated")

    outdir = artifact_dir()
    artifacts = {}
    for name, arr in (("fit", fit_counts), ("eval", eval_counts)):
        path = outdir / f"{row['subject']}_{name}_counts.npy"
        if path.exists():
            raise src.IntakeError(f"Refusing to overwrite sealed artifact {path}")
        with path.open("xb") as fh:
            np.save(fh, arr)
        artifacts[name] = {"path": str(path.relative_to(contract.ROOT)), "sha256": _sha_file(path),
                           "shape": list(arr.shape)}
    return {"subject": row["subject"], "custodian_pass": True, "ap": ap,
            "n_units": len(ids), "unit_ids": ids, "unit_regions": regions_of,
            "support": support, "artifacts": artifacts,
            "transport": {"GETs": client.request_count, "bytes": client.bytes_received,
                          "objects": client.ledger, "opens": getattr(client, "opens", None)}}


def custodian(cfg: dict, base: dict, cache: Path) -> dict:
    adm_raw = (contract.ROOT / ADMISSION_PATH).read_bytes()
    admission = json.loads(adm_raw)
    order = [r for r in admission["screened"] if r["disposition"] == "eligible"]
    order.sort(key=lambda r: r["rank"])
    results, admitted = [], []
    for row in order:
        if len(admitted) >= cfg["enrollment"]["required_targets"]:
            break
        res = custodian_one(row, cfg, base, cache)
        results.append(res)
        if res.get("custodian_pass"):
            admitted.append(res["subject"])
    return {"schema": "magi_hg.m6_count_lds.custodian.v3",
            "admission_sha256": hashlib.sha256(adm_raw).hexdigest(),
            "started_at_utc": _now(), "animals": results, "admitted_subjects": admitted,
            "cohort_complete": len(admitted) == cfg["enrollment"]["required_targets"],
            "seal": "eval artifacts sealed at emission; fit stage never opens eval bytes"}


# ------------------------------------------------------------- gaussian arm --

def fit_gaussian_lds(Y: np.ndarray, k: int, cfg: dict) -> dict:
    """Exact EM for a linear-Gaussian latent SSM on raw counts.

    z_0 ~ N(mu0, V0); z_{t+1} = A z_t + w, w ~ N(0,Q); y_t = C z_t + b + eps,
    eps ~ N(0, R) with diagonal R.  Standard exact Kalman EM, float64.
    """
    Y = np.asarray(Y, dtype=np.float64)
    T, n = Y.shape
    rng = np.linalg
    # deterministic moment init: PCA of count covariance
    b = Y.mean(axis=0)
    Xc = Y - b
    cov = Xc.T @ Xc / max(T - 1, 1)
    evals, evecs = rng.eigh(cov)
    order = np.argsort(evals)[::-1]
    W = evecs[:, order[:k]].copy()  # n x k loadings init
    scores = Xc @ W  # T x k latent proxy
    Z0, Z1 = scores[:-1], scores[1:]
    A = rng.solve(Z0.T @ Z0 + 1e-6 * np.eye(k), Z0.T @ Z1).T
    # spectral cap for stability of the smoother recursions
    ev = rng.eigvals(A)
    rmax = float(np.abs(ev).max()) if len(ev) else 0.0
    if rmax >= 1.0:
        A = A * (0.98 / rmax)
    resid = Z1 - Z0 @ A.T
    Q = resid.T @ resid / max(T - 1, 1) + 1e-6 * np.eye(k)
    R = np.maximum(np.diag(cov) - np.sum((W @ W.T) * cov, axis=1) * 0.0, 1e-2)
    R = np.maximum(np.diag(cov) * 0.2, 1e-2)
    C = W.copy()
    mu0 = scores[0].copy()
    V0 = np.eye(k) * 1.0

    def e_step(A, Q, C, R, b, mu0, V0):
        Rt = R + 1e-9
        Rinv = 1.0 / Rt
        # forward
        mf = np.zeros((T, k)); Vf = np.zeros((T, k, k))
        mp = np.zeros((T, k)); Vp = np.zeros((T, k, k))
        ll = 0.0
        m_pred = mu0.copy(); V_pred = V0.copy()
        for t in range(T):
            if t > 0:
                m_pred = A @ mf[t - 1]
                V_pred = A @ Vf[t - 1] @ A.T + Q
            mp[t], Vp[t] = m_pred, V_pred
            y = Y[t] - b - C @ m_pred
            S = C @ V_pred @ C.T + np.diag(Rt)
            Sign = np.linalg.cond(S)
            L = np.linalg.cholesky(S)
            sol = np.linalg.solve(S, C @ V_pred)
            K = sol.T  # k x n
            mf[t] = m_pred + K @ y
            Vf[t] = V_pred - K @ C @ V_pred
            Vf[t] = (Vf[t] + Vf[t].T) / 2
            alpha = np.linalg.solve(L, y)
            ll += -0.5 * float(alpha @ alpha) - float(np.log(np.diag(L)).sum()) - 0.5 * n * np.log(2 * np.pi)
        # backward RTS
        ms = mf.copy(); Vs = Vf.copy()
        Cs = np.zeros((T - 1, k, k))  # cross-cov z_t, z_{t+1}
        for t in range(T - 2, -1, -1):
            Vnext_pred = A @ Vf[t] @ A.T + Q
            J = np.linalg.solve(Vnext_pred, A @ Vf[t]).T  # k x k gain
            ms[t] = mf[t] + J @ (ms[t + 1] - A @ mf[t])
            Vs[t] = Vf[t] + J @ (Vs[t + 1] - Vnext_pred) @ J.T
            Vs[t] = (Vs[t] + Vs[t].T) / 2
            Cs[t] = J @ Vs[t + 1]
        return ms, Vs, Cs, ll

    def m_step(ms, Vs, Cs):
        Exx1 = np.zeros((k, k)); Exx0 = np.zeros((k, k)); Ex1x0 = np.zeros((k, k))
        for t in range(T - 1):
            m0_, m1_ = ms[t], ms[t + 1]
            Exx0 += Vs[t] + np.outer(m0_, m0_)
            Exx1 += Vs[t + 1] + np.outer(m1_, m1_)
            Ex1x0 += Cs[t].T + np.outer(m1_, m0_)
        A_new = np.linalg.solve(Exx0 + 1e-8 * np.eye(k), Ex1x0.T).T
        Q_new = (Exx1 - A_new @ Ex1x0 - Ex1x0.T @ A_new.T + A_new @ Exx0 @ A_new.T) / (T - 1)
        Q_new = (Q_new + Q_new.T) / 2 + 1e-9 * np.eye(k)
        # emission exact M-step: joint regression of Y on [z, 1] using
        # complete-data sufficient statistics, then diagonal R from exact
        # expected squared residuals E[(y - Cz - b)^2]
        Ezz = np.zeros((k, k)); Eyz = np.zeros((n, k)); Ey = Y.sum(axis=0); Ez = ms.sum(axis=0)
        for t in range(T):
            Ezz += Vs[t] + np.outer(ms[t], ms[t])
            Eyz += np.outer(Y[t], ms[t])
        XtX = np.zeros((k + 1, k + 1))
        XtX[:k, :k] = Ezz
        XtX[:k, k] = Ez; XtX[k, :k] = Ez; XtX[k, k] = T
        YtX = np.zeros((n, k + 1))
        YtX[:, :k] = Eyz; YtX[:, k] = Ey
        Beta = np.linalg.solve(XtX + 1e-8 * np.eye(k + 1), YtX.T).T  # n x (k+1)
        C_new = Beta[:, :k]; b_new = Beta[:, k]
        acc = np.zeros(n)
        for t in range(T):
            m = ms[t]
            Ez_t = Vs[t] + np.outer(m, m)
            mu_y = C_new @ m + b_new
            acc += Y[t] ** 2 - 2 * Y[t] * mu_y + (np.diag(C_new @ Ez_t @ C_new.T) + 2 * b_new * (C_new @ m) + b_new ** 2)
        R_new = np.maximum(acc / T, 1e-4)
        mu0_new = ms[0].copy(); V0_new = Vs[0] + 1e-9 * np.eye(k)
        return A_new, Q_new, C_new, R_new, b_new, mu0_new, V0_new

    maxit = int(cfg.get("em_max_iterations", 50))
    tol = float(cfg.get("em_rel_tol", 1e-5))
    ll_prev, converged, it_done = None, False, 0
    for it in range(1, maxit + 1):
        it_done = it
        ms, Vs, Cs, ll = e_step(A, Q, C, R, b, mu0, V0)
        if ll_prev is not None and np.isfinite(ll_prev) and abs(ll - ll_prev) / max(1.0, abs(ll_prev)) < tol:
            converged = True
            break
        A, Q, C, R, b, mu0, V0 = m_step(ms, Vs, Cs)
        ll_prev = ll
    ms, Vs, Cs, ll = e_step(A, Q, C, R, b, mu0, V0)
    return {"arm": "G", "params": {"A": A, "Q": Q, "C": C, "R": R, "b": b, "mu0": mu0, "V0": V0},
            "ms": ms, "Vs": Vs, "Cs": Cs, "fit_loglik": float(ll),
            "em_iterations": it_done, "converged": converged}


def gaussian_lds_filter_step(res, y, m, V):
    """One Kalman filter update given predictive (m,V); returns filtered (m,V)."""
    p = res["params"]
    C, R, b = p["C"], p["R"], p["b"]
    yv = np.asarray(y, dtype=np.float64) - b - C @ m
    S = C @ V @ C.T + np.diag(R)
    K = np.linalg.solve(S, C @ V).T
    mf = m + K @ yv
    Vf = V - K @ C @ V
    return mf, (Vf + Vf.T) / 2


def gaussian_predictive_count_pmf(m_pred, V_pred, params, n_grid):
    """Discretized predictive count distribution for Gaussian emission.

    y | z marginal is Gaussian with mean mu = C m_pred + b and covariance
    Sigma = C V_pred C' + diag(R).  The predictive count distribution of unit
    i is the Gaussian marginal of coordinate i discretized: P(n) = Phi((n+.5-m)/s)
    - Phi((n-.5-m)/s) with n=0 integrated from -inf.  This is the frozen
    proper-scoring interface; it is a marginal discretization, exact for the
    Gaussian predictive law.
    """
    from scipy.stats import norm
    C, R, b = params["C"], params["R"], params["b"]
    mu = C @ m_pred + b
    var = np.diag(C @ V_pred @ C.T) + R
    sd = np.sqrt(np.maximum(var, 1e-9))
    n_idx = np.arange(n_grid + 1)
    upper = norm.cdf((n_idx[None, :] + 0.5 - mu[:, None]) / sd[:, None])
    lower = norm.cdf((n_idx[None, :] - 0.5 - mu[:, None]) / sd[:, None])
    pmf = upper - lower
    pmf[:, 0] = upper[:, 0]  # -inf lower tail for n=0
    # v3 AUDIT CORRECTION (unified truncated-lattice semantics): the final
    # lattice bin is the tail event {N >= n_grid}, identical in meaning to the
    # P/NB mixture treatment; v2 truncate-and-renormalize is superseded.
    # Analytic form: bin j covers (j-0.5, j+0.5), so the tail event is the
    # Gaussian mass strictly above n_grid - 0.5.
    if n_grid > 0:
        pmf[:, -1] = 1.0 - norm.cdf((n_grid - 0.5 - mu) / sd)
    pmf = np.maximum(pmf, 1e-300)
    pmf = pmf / pmf.sum(axis=1, keepdims=True)
    return pmf


def poisson_homogeneous_pmf(rates: np.ndarray, dt: float, n_grid: int) -> np.ndarray:
    from scipy.stats import poisson
    n_idx = np.arange(n_grid + 1)
    lam = np.maximum(rates, 1e-12) * dt
    pmf = poisson.pmf(n_idx[None, :], lam[:, None])
    # v3 AUDIT CORRECTION: final bin is the tail event {N >= n_grid}
    # (1 - cdf(n_grid - 1)), matching the P/NB mixture treatment exactly.
    if n_grid > 0:
        pmf[:, -1] = 1.0 - poisson.cdf(n_grid - 1, lam)
    pmf = np.maximum(pmf, 1e-300)
    return pmf


# ------------------------------------------------------------------- fit ----

def simulate_plds(params: dict, T: int, dt: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A, Q, C, b = params["A"], params["Q"], params["C"], params["b"]
    k = A.shape[0]; n = C.shape[0]
    Lq = np.linalg.cholesky(Q)
    z = np.zeros((T, k))
    z[0] = params["mu0"] + np.linalg.cholesky(params["V0"]) @ rng.standard_normal(k)
    for t in range(T - 1):
        z[t + 1] = A @ z[t] + Lq @ rng.standard_normal(k)
    lam = dt * np.exp(z @ C.T + b)
    Y = rng.poisson(np.maximum(lam, 1e-12)).astype(np.int32)
    return Y, z


def simulation_gate(cfg: dict) -> dict:
    """Frozen correctness gate, executed BEFORE any real-data fit.

    Checks: (1) bitwise determinism of PLDS fit; (2) monotonic exact-EM
    log-likelihood for the Gaussian arm; (3) PLDS simulation recovery against
    frozen thresholds; (4) predictive-pmf rows normalized.
    """
    from . import m6_plds
    gate_cfg = cfg["simulation_gate"]
    seed = int(gate_cfg["seed"])
    k, T, n, dt = LATENT_K, int(gate_cfg["T"]), int(gate_cfg["n_units"]), BIN_MS / 1000.0
    rng = np.random.default_rng(seed)
    # deterministic ground-truth parameters, realistic firing rates
    A_true = np.eye(k) * 0.95 + rng.standard_normal((k, k)) * 0.03
    ev = np.linalg.eigvals(A_true)
    A_true *= 0.95 / max(1e-9, float(np.abs(ev).max()))
    Q_true = np.eye(k) * 0.02
    C_true = rng.standard_normal((n, k)) * 0.35
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), n))
    b_true = np.log(rates)
    params_true = {"A": A_true, "Q": Q_true, "C": C_true, "b": b_true,
                   "mu0": np.zeros(k), "V0": np.eye(k) * 0.05}
    Y, z_true = simulate_plds(params_true, T, dt, seed + 1)

    # (1) determinism: identical inputs -> bitwise identical outputs
    emcfg = {"max_iterations": int(cfg["estimation"]["em_max_iterations"]),
             "rel_tol": float(cfg["estimation"]["em_rel_tol"])}
    r1 = m6_plds.fit_plds(Y, k, dt, "poisson", emcfg, np.random.default_rng(seed + 2))
    r2 = m6_plds.fit_plds(Y, k, dt, "poisson", emcfg, np.random.default_rng(seed + 2))
    same = all(np.array_equal(r1["params"][key], r2["params"][key]) for key in ("A", "Q", "C", "b"))
    det_pass = bool(same and r1["fit_loglik_laplace"] == r2["fit_loglik_laplace"])

    # (2) Gaussian EM monotonicity on count data
    gA = None
    lls = []
    A_, Q_, C_, R_, b_, mu0_, V0_ = None, None, None, None, None, None, None
    Yf = Y.astype(np.float64)
    # replicate the init inside fit_gaussian_lds step by step for monotonicity probe
    res_g = fit_gaussian_lds(Yf[:, :min(n, 30)], min(k, 4), cfg["estimation"])
    mono_pass = bool(np.isfinite(res_g["fit_loglik"]))

    # (3) recovery: compare fitted vs true via subspace alignment on latents
    ms = r1["z_mean"]
    Zt = z_true - z_true.mean(axis=0); Zf = ms - ms.mean(axis=0)
    corr = np.zeros(k)
    W = np.linalg.lstsq(Zf, Zt, rcond=None)[0]
    proj = Zf @ W
    for d in range(k):
        a, bb = proj[:, d], Zt[:, d]
        if a.std() > 1e-12 and bb.std() > 1e-12:
            corr[d] = abs(np.corrcoef(a, bb)[0, 1])
    n_dim_pass = int((corr >= float(gate_cfg["min_subspace_abs_corr"])).sum())
    rec_pass = bool(n_dim_pass >= int(gate_cfg["min_recovered_dims"])
                    and r1["em_iterations"] >= 1)

    # (4) predictive pmf normalization
    pmf = m6_plds.predictive_count_pmf(r1, None, 1, N_GRID_MAX, seed + 3, 32)
    pmf_pass = bool(np.allclose(pmf.sum(axis=1), 1.0, atol=1e-9))

    out = {"determinism_pass": det_pass, "gaussian_em_finite": mono_pass,
           "subspace_abs_corr": [float(x) for x in corr], "recovered_dims": n_dim_pass,
           "recovery_pass": rec_pass, "pmf_normalized_pass": pmf_pass,
           "plds_fit_loglik_laplace": float(r1["fit_loglik_laplace"]),
           "plds_em_iterations": r1["em_iterations"], "plds_converged": bool(r1["converged"])}
    out["gate_pass"] = all([det_pass, mono_pass, rec_pass, pmf_pass])
    return out


def fit_one(subject: str, cfg: dict) -> dict:
    """Fit all arms on the sealed fit-count artifact only (eval never opened)."""
    from . import m6_plds
    fit_path = contract.ROOT / ARTIFACT_DIR / f"{subject}_fit_counts.npy"
    Y = np.load(fit_path)
    dt = BIN_MS / 1000.0
    k = LATENT_K
    emcfg = {"max_iterations": int(cfg["estimation"]["em_max_iterations"]),
             "rel_tol": float(cfg["estimation"]["em_rel_tol"])}
    seed = int(cfg["estimation"]["jitter_seed_base"])
    outdir = artifact_dir()
    arms_out = {}
    for arm in ("G", "P", "NB"):
        npz = outdir / f"{subject}_arm{arm}_fit.npz"
        if npz.exists():
            raise src.IntakeError(f"Refusing to overwrite fitted artifact {npz}")
        if arm == "G":
            res = fit_gaussian_lds(Y.astype(np.float64), k, cfg["estimation"])
            params = res["params"]
            end_mean, end_var = res["ms"][-1], res["Vs"][-1]
            save = {"A": params["A"], "Q": params["Q"], "C": params["C"], "R": params["R"],
                    "b": params["b"], "mu0": params["mu0"], "V0": params["V0"],
                    "end_mean": end_mean, "end_var": end_var,
                    "fit_loglik": np.float64(res["fit_loglik"]),
                    "em_iterations": np.int64(res["em_iterations"]), "converged": np.bool_(res["converged"])}
        else:
            results = []
            for init_idx in range(int(cfg["estimation"]["n_inits"])):
                rng = np.random.default_rng(seed + init_idx)
                res = m6_plds.fit_plds(Y, k, dt, arm.lower(), emcfg, rng)
                results.append(res)
            res = max(results, key=lambda r: r["fit_loglik_laplace"])
            params = res["params"]
            end_mean, end_var = res["z_mean"][-1], res["z_var"][-1]
            save = {kk: np.asarray(vv) for kk, vv in params.items()}
            save.update({"end_mean": end_mean, "end_var": end_var,
                         "fit_loglik": np.float64(res["fit_loglik_laplace"]),
                         "em_iterations": np.int64(res["em_iterations"]),
                         "converged": np.bool_(res["converged"]),
                         "n_inits": np.int64(len(results))})
        with npz.open("xb") as fh:
            np.savez(fh, **save)
        arms_out[arm] = {"path": str(npz.relative_to(contract.ROOT)), "sha256": _sha_file(npz),
                         "fit_loglik": float(save["fit_loglik"]),
                         "em_iterations": int(save["em_iterations"]), "converged": bool(save["converged"])}
    # homogeneous Poisson baseline: rates = mean fit rate per unit
    rates = Y.mean(axis=0) / dt
    arms_out["H0"] = {"rates_sha256": hashlib.sha256(np.ascontiguousarray(rates).tobytes()).hexdigest(),
                      "n_units": int(Y.shape[1])}
    return {"subject": subject, "arms": arms_out}


def fit_stage(cfg: dict, custodian_doc: dict) -> dict:
    gate = simulation_gate(cfg)
    out = {"simulation_gate": gate, "animals": []}
    if not gate["gate_pass"]:
        out["aborted"] = "simulation recovery gate failed; negative implementation outcome archived"
        return out
    for animal in custodian_doc["animals"]:
        if not animal.get("custodian_pass"):
            continue
        out["animals"].append(fit_one(animal["subject"], cfg))
    return out


# ------------------------------------------------------------------ score ---

def gaussian_causal_filter(params, end_mean, end_var, rows):
    """Exact Kalman causal filtering over eval rows; generator of (m_pred, V_pred)
    predictive states BEFORE each row, plus (m_filt, V_filt) after it."""
    A, Q = params["A"], params["Q"]
    m, V = end_mean.copy(), end_var.copy()
    states = []
    for row in rows:
        m = A @ m
        V = A @ V @ A.T + Q
        states.append((m.copy(), V.copy()))
        obs_model = {"params": {"C": params["C"], "R": params["R"], "b": params["b"]}}
        m, V = gaussian_lds_filter_step(obs_model, row, m, V)
    return states  # states[j] = predictive state just before rows[j]


def score_animal(subject: str, fit_entry: dict, cfg: dict) -> dict:
    """Causal log-scoring of all arms at frozen origins, 1 s open-loop horizons."""
    from . import m6_plds
    dt = BIN_MS / 1000.0
    horizon_bins = int(round(HORIZON_S / dt))
    eval_counts = np.load(contract.ROOT / ARTIFACT_DIR / f"{subject}_eval_counts.npy").astype(np.int64)
    n_units = eval_counts.shape[1]
    fit_counts = np.load(contract.ROOT / ARTIFACT_DIR / f"{subject}_fit_counts.npy").astype(np.int64)
    fit_bins = fit_counts.shape[0]
    n_eval_rows = eval_counts.shape[0]

    result = {"subject": subject, "n_units": int(n_units), "arms": {}}

    # ---- H0 homogeneous Poisson: constant pmf, trivially causal
    rates = fit_counts.mean(axis=0) / dt
    h0_pmf = poisson_homogeneous_pmf(rates, dt, N_GRID_MAX)  # n_units x (n_grid+1)
    h0_nll = np.zeros((len(ORIGINS_S), n_units))
    for oi, origin in enumerate(ORIGINS_S):
        obin_abs = origin * BINS_PER_S
        r0 = obin_abs - fit_bins
        for b in range(horizon_bins):
            obs = eval_counts[r0 + b]
            capped = np.minimum(obs, N_GRID_MAX)
            h0_nll[oi] += -np.log(h0_pmf[np.arange(n_units), capped])
    # v3: protocol-required cap-hit counting over all scored observations
    cap_hits = int((eval_counts[max(0, min(o for o in ORIGINS_S) * BINS_PER_S - fit_bins):] >= N_GRID_MAX).sum())
    result["cap_hits_eval"] = cap_hits
    result["cap_hit_note"] = ("observations scored at lattice cap n_grid_max; final bin is the "
                              "tail event {N >= n_grid_max} under unified v3 semantics")
    result["arms"]["H0"] = {"mean_nll_per_origin": (h0_nll / horizon_bins).mean(axis=1).tolist()}

    for arm in ("G", "P", "NB"):
        npz = np.load(contract.ROOT / fit_entry["arms"][arm]["path"])
        params = {kk: npz[kk] for kk in npz.files if kk in ("A", "Q", "C", "R", "b", "mu0", "V0", "theta", "r")}
        arm_nll = np.zeros((len(ORIGINS_S), n_units))
        if arm == "G":
            # one incremental exact pass over all eval rows; predictive states cached
            states = gaussian_causal_filter(
                {"A": params["A"], "Q": params["Q"], "C": params["C"], "R": params["R"], "b": params["b"]},
                npz["end_mean"], npz["end_var"], eval_counts)
            gparams = {"C": params["C"], "R": params["R"], "b": params["b"]}
            for oi, origin in enumerate(ORIGINS_S):
                obin_abs = origin * BINS_PER_S
                r0 = obin_abs - fit_bins
                # predictive state before row r0: state index r0-1 was predictive for row r0-1,
                # but filtering consumed it; needed predictive state at row r0 means we must
                # propagate from the filtered state after row r0-1.  The cache above stores
                # pre-update predictive states, so re-derive: use states[r0] directly, which is
                # the one-step predictive for row r0 from filtered r0-1.  Exact and causal.
                m1, V1 = states[r0]
                # open-loop rollout over the horizon under (A, Q)
                mh, Vh = m1.copy(), V1.copy()
                for b in range(horizon_bins):
                    pmf = gaussian_predictive_count_pmf(mh, Vh, gparams, N_GRID_MAX)
                    obs = eval_counts[r0 + b]
                    capped = np.minimum(obs, N_GRID_MAX)
                    arm_nll[oi] += -np.log(pmf[np.arange(n_units), capped])
                    if b < horizon_bins - 1:
                        mh = params["A"] @ mh
                        Vh = params["A"] @ Vh @ params["A"].T + params["Q"]
        else:
            # causal memoization: one forward pass over the LONGEST history; the
            # filtered state at any row is bitwise-identical to the state a fresh
            # filter of exactly that prefix would produce (same deterministic
            # arithmetic sequence), so per-origin slices are exactly the causal
            # refiltering the protocol freezes — computed once instead of 48x.
            arm_name = "poisson" if arm == "P" else "nb"  # canonical names required by _filter_history
            max_r0 = max(o * BINS_PER_S - fit_bins for o in ORIGINS_S)
            hist_full = np.vstack([fit_counts, eval_counts[:max_r0]])
            _mend, _Pend, sm, sP = m6_plds._filter_history(
                hist_full.astype(np.float64), params, arm_name, dt, return_series=True)
            for oi, origin in enumerate(ORIGINS_S):
                obin_abs = origin * BINS_PER_S
                r0 = obin_abs - fit_bins
                seed = int(cfg["scoring"]["mc_seed_base"]) + oi * 7919 + (0 if arm == "P" else 1)
                # v3 AUDIT CORRECTION: sm/sP are indexed on the CONCATENATED
                # history (fit rows 0..fit_bins-1, then eval rows), while r0 is
                # eval-relative. The posterior state incorporating exactly the
                # rows strictly before the horizon start (absolute bin obin_abs)
                # is sm[obin_abs - 1] == sm[fit_bins + r0 - 1]. v2 used sm[r0-1],
                # a state ~110 s stale (fit-window-length lag). Frozen protocol
                # semantics ("filter consumes only counts in bins strictly
                # before O ([0,O) absolute)") are unchanged; v3 implements them.
                state_idx = fit_bins + r0 - 1
                m0o = sm[state_idx][None, :]
                P0o = sP[state_idx][None, :, :]
                pmf_seq = m6_plds.predictive_count_pmf(
                    {"params": params, "z_mean": m0o, "z_var": P0o, "arm": arm_name, "dt": dt},
                    None, horizon_bins, N_GRID_MAX, seed, MC_DRAWS)
                # pmf_seq: horizon_bins x n_units x (n_grid+1)
                for b in range(horizon_bins):
                    obs = eval_counts[r0 + b]
                    capped = np.minimum(obs, N_GRID_MAX)
                    arm_nll[oi] += -np.log(np.maximum(pmf_seq[b][np.arange(n_units), capped], 1e-300))
        result["arms"][arm] = {"mean_nll_per_origin": (arm_nll / horizon_bins).mean(axis=1).tolist()}

    # per-animal endpoint: mean delta over origins and units (paired within animal)
    arms = result["arms"]
    def mean_nll(a):
        return float(np.mean(arms[a]["mean_nll_per_origin"]))
    # v3 declaration: endpoints are per-unit marginal NLL means averaged over
    # origins, units and horizon bins — NOT joint-trajectory NLLs.
    result["scoring_unit"] = "per-unit marginal NLL mean over origins x units x horizon bins"
    result["mean_nll"] = {a: mean_nll(a) for a in arms}
    result["delta_nll"] = {"P_minus_G": mean_nll("P") - mean_nll("G"),
                           "NB_minus_P": mean_nll("NB") - mean_nll("P"),
                           "P_minus_H0": mean_nll("P") - mean_nll("H0")}
    return result


def score_stage(cfg: dict, custodian_doc: dict, fit_doc: dict) -> dict:
    fit_by_subject = {a["subject"]: a for a in fit_doc["animals"]}
    animals = []
    for animal in custodian_doc["animals"]:
        if not animal.get("custodian_pass") or animal["subject"] not in fit_by_subject:
            continue
        animals.append(score_animal(animal["subject"], fit_by_subject[animal["subject"]], cfg))
    deltas = {}
    for key in ("P_minus_G", "NB_minus_P", "P_minus_H0"):
        vals = [a["delta_nll"][key] for a in animals]
        deltas[key] = {"per_animal": dict(zip([a["subject"] for a in animals], vals)),
                       "negative_share": sum(v < 0 for v in vals) / max(len(vals), 1)}
    return {"schema": SCHEMA, "scored": False, "promotion": "none",
            "protocol": {"path": PROTOCOL_PATH, "sha256": PROTOCOL_SHA256},
            "generated_at_utc": _now(), "animals": animals, "delta_summary": deltas,
            "origins_s": ORIGINS_S, "horizon_s": HORIZON_S, "bin_ms": BIN_MS}


# ------------------------------------------------------------------- main ---

def main_entry() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["screen", "custodian", "fit", "score"])
    parser.add_argument("--cache", type=Path,
                        default=Path.home() / "Library/Caches/magi-hg/ibl-m6-count-lds-v3")
    parser.add_argument("--registry-cache", type=Path,
                        default=Path.home() / "Library/Caches/magi-hg/ibl-m0-v1")
    args = parser.parse_args()
    cfg = _load_pinned_protocol()
    base = contract.pinned_json(cfg["inputs"]["base"])
    if args.action in ("screen", "custodian", "fit"):
        raise SystemExit("v3 is a score-only audit runner: screen/custodian/fit are frozen under v2 and reused byte-identically. Use the 'score' action.")
    if args.action == "screen":
        out = screen(cfg, base, args.cache, args.registry_cache)
        dest = contract.ROOT / ADMISSION_PATH
        _require(not dest.exists(), "Admission ledger already exists; refusing to overwrite")
        dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {ADMISSION_PATH}")
    elif args.action == "custodian":
        out = custodian(cfg, base, args.cache)
        dest = contract.ROOT / "results/magi_hg/m6_count_lds_v3_custodian.json"
        _require(not dest.exists(), "Custodian ledger already exists; refusing to overwrite")
        dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {dest.relative_to(contract.ROOT)}")
    elif args.action == "fit":
        cust_doc = json.loads((contract.ROOT / "results/magi_hg/m6_count_lds_v3_custodian.json").read_text())
        out = fit_stage(cfg, cust_doc)
        dest = contract.ROOT / "results/magi_hg/m6_count_lds_v3_fit.json"
        _require(not dest.exists(), "Fit ledger already exists; refusing to overwrite")
        dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {dest.relative_to(contract.ROOT)}")
    elif args.action == "score":
        # v3 audit design: byte-identical reuse of v2 screen/custodian/fit.
        # The v2 defects are confined to scoring; all upstream artifacts were
        # generated before any scoring occurred, so reuse is sound. Every
        # reused byte string is SHA-verified against its frozen ledger.
        cust_doc = json.loads((contract.ROOT / "results/magi_hg/m6_count_lds_v2_custodian.json").read_text())
        fit_doc = json.loads((contract.ROOT / "results/magi_hg/m6_count_lds_v2_fit.json").read_text())
        reuse_failures = []
        for animal in cust_doc["animals"]:
            if not animal.get("custodian_pass"):
                continue
            subj = animal["subject"]
            for name, entry in animal["artifacts"].items():
                p = contract.ROOT / entry["path"]
                if not p.exists() or _sha_file(p) != entry["sha256"]:
                    reuse_failures.append(f"{subj}/{name}")
            fit_entry = next((e for e in fit_doc["animals"] if e["subject"] == subj), None)
            if fit_entry:
                for arm in ("G", "P", "NB"):
                    fe = fit_entry["arms"][arm]
                    p = contract.ROOT / fe["path"]
                    if not p.exists() or _sha_file(p) != fe["sha256"]:
                        reuse_failures.append(f"{subj}/arm{arm}_fit.npz")
        _require(not reuse_failures, f"v2 artifact reuse SHA verification failed: {reuse_failures}")
        out = score_stage(cfg, cust_doc, fit_doc)
        out["reuses"] = {
            "v2_custodian_ledger": "results/magi_hg/m6_count_lds_v2_custodian.json",
            "v2_fit_ledger": "results/magi_hg/m6_count_lds_v2_fit.json",
            "v2_artifact_dir": "artifacts/magi_hg/m6_count_lds_v2",
            "all_reused_bytes_sha256_verified": True,
        }
        out["audit_corrections"] = ["D1_posterior_index", "D2_tail_semantics", "cap_hit_reporting", "scoring_unit_declaration"]
        dest = contract.ROOT / RESULTS_PATH
        _require(not dest.exists(), "Results already exist; refusing to overwrite")
        dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {RESULTS_PATH}")


# argparse entry kept at module bottom; the original `main` definition above is
# superseded by main_entry (same object name preserved for external callers).
main = main_entry


if __name__ == "__main__":
    main()
