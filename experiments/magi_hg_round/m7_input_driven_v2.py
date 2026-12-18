"""M7 input-driven dynamics v2: audit-revision runner (magi_hg.m7.protocol.v2).

Revision cause (M7-Input-Audit, P0):
  * signed_contrast encoding defect: v1 required BOTH contrastLeft/contrastRight finite,
    but IBL unilateral encoding uses NaN on the non-stimulated side.  Post-mortem: 0 valid
    trials passed the v1 filter in every animal; the channel was identically zero.
  * placebo seam artifact: v1 circularly shifted wheel POSITION then differentiated across
    the wrap, creating ~632 sigma velocity spikes and NLL divergence 1e5-1e9 — a void placebo.

v2 scope: input-side re-extraction and M7-0 level re-execution (I0/I1 + E_input) with a
pre-registered decision rule for a conditional I3 refit.  Count artifacts are reused bitwise
from the v1 custodian (input-independent by construction), SHA-verified against the v1 ledger.
No network access anywhere in this module: trial/wheel sidecars are re-opened from the
byte-pinned local cache.

Frozen files are never edited; v1 machinery is imported pure-function only.

Actions:
  custodian   rebuild v2 input artifacts offline + A7 data-semantics acceptance per animal
  fit         I0/I1 ridge-Poisson panel fits on v2 fit inputs + v1 counts
  validate    future-truncation causality test + v2 seam-free placebo battery
  score       E_input per animal on v2 artifacts
  accept      aggregate acceptance tests + pre-registered I3-refit decision rule
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m7_input_driven as v1  # noqa: E402  (frozen, import-only)
from experiments.magi_hg_round.m7_input_driven import (  # noqa: E402
    DT, FIT_BINS, TOT_BINS, WIN_S, HORIZON_BINS, ORIGIN0_BIN,
    U_CHANNELS, F_CHANNELS, RECENCY_KEYS, PLACEBO_SEEDS, PLACEBO_THRESHOLD,
    require, sha256_file, sha256_bytes, read_trials, complete_mask, open_sidecar,
    animal_sidecar_pin, build_features, rollout_metadata, fit_glm_panel, score_e_input,
    load_inputs,
)

PROTOCOL = {"path": "results/magi_hg/m7_v2_protocol.json",
            "sha256": "167504c84038b957eb1a2713bb5f31fc485460f915fcb6a7da9a37937e0be8bb"}

V1_CUSTODIAN = ROOT / "results/magi_hg/m7_v1_custodian.json"
ART = ROOT / "artifacts/magi_hg/m7_v2"
CUSTODIAN_OUT = ROOT / "results/magi_hg/m7_v2_custodian.json"
FIT_OUT = ROOT / "results/magi_hg/m7_v2_fit.json"
VALIDATE_OUT = ROOT / "results/magi_hg/m7_v2_validation.json"
SCORE_OUT = ROOT / "results/magi_hg/m7_v2_score.json"
ACCEPT_OUT = ROOT / "results/magi_hg/m7_v2_acceptance.json"

WHEEL_COLS = [0, 1, 7, 8, 9, 10, 11]   # wheel-derived feature columns (placebo block A)
EVENT_COLS = [2, 3, 4, 5, 6, 12]       # event-derived feature columns (placebo block B)
PLACEBO_SHIFT_MIN_S = 20.0
PLACEBO_SHIFT_MAX_S = 160.0


def load_protocol() -> dict:
    blob = (ROOT / PROTOCOL["path"]).read_bytes()
    require(sha256_bytes(blob) == PROTOCOL["sha256"],
            "M7 v2 protocol bytes do not match the pinned SHA-256")
    return json.loads(blob)


# ------------------------------------------------------------------ corrected streams

def trial_event_streams_v2(tr: dict, valid: np.ndarray):
    """Corrected contrast stream per the v2 protocol.

    has_contrast(tr) = isfinite(contrastLeft) OR isfinite(contrastRight);
    signed value = (contrastRight if finite else 0) - (contrastLeft if finite else 0).
    Zero-contrast probes are legitimate stimuli carrying exact value 0.0.
    Events are timed at their bearing trial's stimOn_times and must be finite.
    """
    ev = {key: np.sort(tr[key][valid & np.isfinite(tr[key])]) for key in RECENCY_KEYS}
    left, right = tr["contrastLeft"], tr["contrastRight"]
    fin_l, fin_r = np.isfinite(left), np.isfinite(right)
    has_c = valid & np.isfinite(tr["stimOn_times"]) & (fin_l | fin_r)
    cstim = tr["stimOn_times"][has_c]
    cvals = (np.where(fin_l, left, 0.0) * -1.0 + np.where(fin_r, right, 0.0))[has_c]
    order = np.argsort(cstim, kind="stable")
    return ev, cstim[order], cvals[order], has_c


# ------------------------------------------------------------------ A7 data semantics

def data_semantics_acceptance(tr: dict, valid: np.ndarray, stim_c: np.ndarray,
                              c_sorted: np.ndarray, U_fit: np.ndarray) -> dict:
    """A7 battery, per animal.  Hard requirements raise; soft metrics are reported."""
    left, right = tr["contrastLeft"], tr["contrastRight"]
    fin_l, fin_r = np.isfinite(left), np.isfinite(right)
    stim_t = tr["stimOn_times"]
    has_c = valid & np.isfinite(stim_t) & (fin_l | fin_r)

    # 1. unilateral xor encoding among stream-entering trials
    idx_stream = np.where(has_c)[0]
    xor_count = int((fin_l[idx_stream] ^ fin_r[idx_stream]).sum())
    both_count = int((fin_l[idx_stream] & fin_r[idx_stream]).sum())
    neither_count = int((~fin_l[idx_stream] & ~fin_r[idx_stream]).sum())
    require(neither_count == 0, "A7: neither-finite trial entered the contrast stream")
    require(both_count == 0, "A7: bilateral (both-finite) trial present; v2 semantics undefined, halt")

    # 2. zero-probe preservation: table probes vs exact-zero stream entries
    probe_mask = valid & (fin_l ^ fin_r) & (
        ((fin_l) & (left == 0.0)) | ((fin_r) & (right == 0.0)))
    n_probe_table = int(probe_mask.sum())
    n_zero_stream = int((c_sorted == 0.0).sum())
    require(n_zero_stream == n_probe_table,
            f"A7: zero-probe count mismatch stream={n_zero_stream} table={n_probe_table}")

    # 3. distribution consistency: stream multiset == raw-table recomputation
    table_vals = (np.where(fin_l, left, 0.0) * -1.0 + np.where(fin_r, right, 0.0))[has_c]
    require(np.array_equal(np.sort(table_vals), np.sort(c_sorted)),
            "A7: signed-contrast stream multiset differs from raw-table recomputation")

    # 4. event conservation
    require(len(stim_c) == int(has_c.sum()),
            f"A7: contrast event count {len(stim_c)} != valid-with-contrast {int(has_c.sum())}")

    # 5. nonzero coverage on fit rows: per-channel variance + effective rank of U
    var = U_fit.var(axis=0)
    require(var[4] > 0.0, "A7: signed_contrast variance is zero on the fit window")
    sv = np.linalg.svd(U_fit - U_fit.mean(axis=0), compute_uv=False)
    eff_rank = int((sv > 1e-10 * sv[0]).sum()) if sv.size and sv[0] > 0 else 0

    # 6. causal timestamps: stream strictly ordered; as-of unit test
    require(np.all(np.diff(stim_c) >= 0.0), "A7: contrast stream not ordered")
    # as-of semantics micro-test: last event strictly before s is returned, never one at/after
    test_events = np.array([1.0, 2.0, 2.0, 5.0])
    edges_t = np.array([0.5, 1.0, 2.0, 2.5, 5.0])
    idx = np.searchsorted(test_events, edges_t, side="left") - 1
    got = np.where(idx >= 0, test_events[np.clip(idx, 0, None)], -np.inf)
    expect = np.array([-np.inf, -np.inf, 1.0, 2.0, 2.0])  # tau < s strictly
    require(np.array_equal(got, expect), "A7: as-of searchsorted semantics regression")

    return {"xor_unilateral": xor_count, "both_finite": both_count, "neither_finite": neither_count,
            "zero_probes": n_probe_table, "n_contrast_events": int(len(stim_c)),
            "u_channel_variance": {U_CHANNELS[i]: float(var[i]) for i in range(len(U_CHANNELS))},
            "u_effective_rank": eff_rank, "a7_pass": True}


# ------------------------------------------------------------------ custodian (offline)

def action_custodian(cache: Path) -> dict:
    proto = load_protocol()
    v1cust = json.loads(V1_CUSTODIAN.read_text())
    require(v1cust["protocol_sha256"] == v1.PROTOCOL["sha256"], "v1 custodian ledger drift")
    ART.mkdir(parents=True, exist_ok=True)
    animals = []
    for animal in v1cust["animals"]:
        if not animal.get("custodian_pass"):
            animals.append({"subject": animal["subject"], "custodian_pass": False,
                            "cause": "not admitted at v1 custodian"})
            continue
        subject = animal["subject"]
        t0, end = float(animal["t0"]), float(animal["window"][1])
        # --- counts reuse: verify v1 artifact SHAs bitwise against the v1 ledger
        counts_refs = {}
        for slot in ("fit_counts", "eval_counts"):
            ref = animal["artifacts"][slot]
            p = ROOT / ref["path"]
            require(p.is_file(), f"v1 counts artifact missing: {ref['path']}")
            require(sha256_file(p) == ref["sha256"], f"v1 counts SHA mismatch {subject}/{slot}")
            counts_refs[slot] = {"path": ref["path"], "sha256": ref["sha256"], "reuse": "bitwise-v1"}
        # --- corrected input reconstruction from byte-pinned sidecars (offline)
        tr = read_trials(open_sidecar(cache, animal_sidecar_pin(subject, "trial")))
        wheel_t = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_t")), allow_pickle=False)
        wheel_x = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_x")), allow_pickle=False)
        valid = complete_mask(tr)
        ev, stim_c, c_sorted, has_c = trial_event_streams_v2(tr, valid)
        require(np.all(np.diff(stim_c) >= 0.0), "contrast stream unordered")
        edges = t0 + np.arange(TOT_BINS) * DT
        F, U = build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges)
        require(np.all(np.isfinite(F)), "non-finite feature rows")
        meta = rollout_metadata(ev, stim_c, c_sorted, wheel_t, wheel_x, edges)
        meta_blob = json.dumps(meta, sort_keys=True).encode()
        a7 = data_semantics_acceptance(tr, valid, stim_c, c_sorted, U[:FIT_BINS])
        pieces = dict(counts_refs)
        for name, payload in (
            ("fit_inputs", {"F": F[:FIT_BINS].copy(), "U": U[:FIT_BINS].copy(),
                            "channels": np.array(F_CHANNELS), "u_channels": np.array(U_CHANNELS),
                            "rollout": np.frombuffer(meta_blob, dtype=np.uint8)}),
            ("eval_inputs", {"F": F[FIT_BINS:].copy(), "U": U[FIT_BINS:].copy(),
                             "channels": np.array(F_CHANNELS), "u_channels": np.array(U_CHANNELS),
                             "rollout": np.frombuffer(meta_blob, dtype=np.uint8)}),
        ):
            p = ART / f"{subject}_{name}.npz"
            np.savez(p, **payload)
            pieces[name] = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)}
        mf = json.loads(np.load(ART / f"{subject}_fit_inputs.npz")["rollout"].tobytes().decode())
        me = json.loads(np.load(ART / f"{subject}_eval_inputs.npz")["rollout"].tobytes().decode())
        require(mf == me, "rollout metadata not bitwise identical across artifacts")
        animals.append({
            "subject": subject, "custodian_pass": True, "t0": t0, "window": [t0, end],
            "n_units": animal["n_units"], "unit_ids": animal["unit_ids"],
            "a7_data_semantics": a7,
            "artifacts": pieces,
        })
        print(f"[custodian] {subject}: contrast events {a7['n_contrast_events']}, "
              f"zero probes {a7['zero_probes']}, contrast var {a7['u_channel_variance']['signed_contrast']:.4f}",
              flush=True)
    out = {"schema": "magi_hg.m7.custodian.v2", "protocol_sha256": PROTOCOL["sha256"],
           "v1_custodian_sha256": sha256_file(V1_CUSTODIAN),
           "sealed_at_utc": datetime.now(timezone.utc).isoformat(), "animals": animals}
    CUSTODIAN_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    ok = [a["subject"] for a in animals if a.get("custodian_pass")]
    print(f"custodian v2: sealed {len(ok)}/{len(animals)}: {ok}")
    return out


# ------------------------------------------------------------------ fit

def load_counts_v1(animal: dict, slot: str) -> np.ndarray:
    ref = animal["artifacts"][slot]
    arr = np.load(ROOT / ref["path"])
    return arr


def action_fit(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    require(cust["protocol_sha256"] == PROTOCOL["sha256"], "custodian v2 protocol drift")
    fits = []
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        fit_counts = load_counts_v1(animal, "fit_counts")
        require(fit_counts.shape[0] == FIT_BINS, "fit counts rows exceed the frozen fit span")
        F, _U, _meta = load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
        require(F.shape == (FIT_BINS, len(F_CHANNELS)), "fit inputs shape wrong")
        panel = fit_glm_panel(F, fit_counts, animal["unit_ids"])
        fit_blob = {"subject": subject, **panel}
        p = ART / f"{subject}_i1_fit.json"
        p.write_text(json.dumps(fit_blob, sort_keys=True) + "\n")
        fits.append({"subject": subject, "fit_path": str(p.relative_to(ROOT)),
                     "fit_sha256": sha256_file(p), "n_units": int(fit_counts.shape[1])})
        print(f"[fit] {subject} done", flush=True)
    out = {"schema": "magi_hg.m7.fit.v2", "protocol_sha256": PROTOCOL["sha256"],
           "custodian_sha256": sha256_file(CUSTODIAN_OUT),
           "fit_at_utc": datetime.now(timezone.utc).isoformat(), "folds": v1.FOLDS,
           "lambda_grid": list(v1.LAMBDA_GRID), "animals": fits}
    FIT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"fit v2: {len(fits)} animals")
    return out


# ------------------------------------------------------------------ placebo v2

def circular_shift_events(ev: dict, stim_c: np.ndarray, c_sorted: np.ndarray,
                          t0: float, shift: float):
    """Circular shift of event times inside [t0, t0+180), shared shift; contrast property
    travels with its stim event.  Point events: no seam artifact possible."""
    end = t0 + WIN_S
    ev2 = {}
    for key, arr in ev.items():
        arr = arr.copy()
        sel = (arr >= t0) & (arr < end)
        arr[sel] = t0 + (arr[sel] - t0 + shift) % WIN_S
        ev2[key] = np.sort(arr)
    sc = stim_c.copy()
    sel = (sc >= t0) & (sc < end)
    sc[sel] = t0 + (sc[sel] - t0 + shift) % WIN_S
    order = np.argsort(sc, kind="stable")
    return ev2, sc[order], c_sorted[order]


def build_placebo_features(F_true: np.ndarray, ev2, sc2, cs2, wheel_t, wheel_x,
                           edges: np.ndarray, shift_bins: int):
    """Seam-free composite placebo matrix: wheel block circularly row-shifted as VALUES,
    event block rebuilt from circularly shifted streams.  Same shift for both blocks."""
    rolled_wheel = np.roll(F_true[:, WHEEL_COLS], shift_bins, axis=0)
    F_ev, _ = build_features(wheel_t, wheel_x, ev2, sc2, cs2, edges)
    Fp = F_true.copy()
    Fp[:, WHEEL_COLS] = rolled_wheel
    Fp[:, EVENT_COLS] = F_ev[:, EVENT_COLS]
    return Fp


def placebo_metadata(ev2, sc2, cs2, wheel_t, wheel_x, edges, Fp):
    """Rollout metadata for shifted streams, with wheel freeze fields overridden by the
    shifted wheel-block rows at each origin bin (consistency with the composite matrix)."""
    meta = rollout_metadata(ev2, sc2, cs2, wheel_t, wheel_x, edges)
    for origin in meta["origins"]:
        ob = origin["origin_bin"]
        origin["frozen_wheel_speed_signed"] = float(Fp[ob, 0])
        origin["frozen_wheel_speed_abs"] = float(Fp[ob, 1])
    return meta


def action_validate(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    fits = json.loads(FIT_OUT.read_text())
    require(fits["protocol_sha256"] == PROTOCOL["sha256"], "fit v2 protocol drift")
    results = {}
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        t0 = float(animal["t0"])
        tr = read_trials(open_sidecar(cache, animal_sidecar_pin(subject, "trial")))
        valid = complete_mask(tr)
        ev, stim_c, c_sorted, _hc = trial_event_streams_v2(tr, valid)
        wheel_t = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_t")), allow_pickle=False)
        wheel_x = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_x")), allow_pickle=False)
        edges = t0 + np.arange(TOT_BINS) * DT
        F_true, _U_true = build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges)
        # --- future-truncation causality test at O* = t0+120 (bin 2400)
        ostar = t0 + ORIGIN0_BIN * DT
        wt_trunc = wheel_t[wheel_t < ostar]
        wx_trunc = wheel_x[:len(wt_trunc)]
        ev_t = {key: arr[arr < ostar] for key, arr in ev.items()}
        keep_c = stim_c < ostar
        F_trunc, _ = build_features(wt_trunc, wx_trunc, ev_t, stim_c[keep_c], c_sorted[keep_c], edges)
        pre = slice(0, ORIGIN0_BIN)
        trunc_pass = bool(np.array_equal(F_trunc[pre], F_true[pre]))
        meta_true = rollout_metadata(ev, stim_c, c_sorted, wheel_t, wheel_x, edges)["origins"][0]
        meta_trunc = rollout_metadata(ev_t, stim_c[keep_c], c_sorted[keep_c],
                                      wt_trunc, wx_trunc, edges)["origins"][0]
        meta_same = json.dumps(meta_true, sort_keys=True) == json.dumps(meta_trunc, sort_keys=True)
        trunc_pass = trunc_pass and meta_same
        # bitwise artifact-consistency check: custodian artifact vs live reconstruction
        F_art, _Ua, _ma = load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
        artifact_bitwise = bool(np.array_equal(F_art, F_true[:FIT_BINS]))
        # --- seam-free placebo battery
        fit_counts = load_counts_v1(animal, "fit_counts")
        eval_counts = load_counts_v1(animal, "eval_counts")
        placebo = []
        for seed in PLACEBO_SEEDS:
            rng = np.random.default_rng(seed)
            # integer-bin uniform in [400, 3200) bins == uniform in [20, 160) s on the bin
            # lattice (the only meaningful quantum); avoids float-rounding edge cases
            shift_bins = int(rng.integers(400, 3200))
            shift = shift_bins * DT
            require(PLACEBO_SHIFT_MIN_S <= shift < PLACEBO_SHIFT_MAX_S, "placebo shift out of range")
            ev2, sc2, cs2 = circular_shift_events(ev, stim_c, c_sorted, t0, shift)
            Fp = build_placebo_features(F_true, ev2, sc2, cs2, wheel_t, wheel_x, edges, shift_bins)
            meta2 = placebo_metadata(ev2, sc2, cs2, wheel_t, wheel_x, edges, Fp)
            panel = fit_glm_panel(Fp[:FIT_BINS], fit_counts, animal["unit_ids"])
            sc_row = score_e_input(animal, panel, eval_counts, Fp[FIT_BINS:], meta2)
            placebo.append({"seed": seed, "shift_s": round(shift, 4),
                            "shift_bins": shift_bins, "E_input": sc_row["E_input"]})
            print(f"  [placebo] {subject} seed {seed} shift {shift:.2f}s "
                  f"E_input {sc_row['E_input']:+.5f}", flush=True)
        placebo_pass = all(p["E_input"] >= PLACEBO_THRESHOLD for p in placebo)
        results[subject] = {"future_truncation_pass": trunc_pass,
                            "rollout_meta_invariant": meta_same,
                            "artifact_bitwise": artifact_bitwise,
                            "placebo": placebo, "placebo_pass": placebo_pass}
        print(f"[validate] {subject}: trunc={trunc_pass} bitwise={artifact_bitwise} "
              f"placebo_pass={placebo_pass}", flush=True)
    allpass = all(r["future_truncation_pass"] and r["placebo_pass"] and r["artifact_bitwise"]
                  for r in results.values())
    out = {"schema": "magi_hg.m7.validation.v2", "protocol_sha256": PROTOCOL["sha256"],
           "validated_at_utc": datetime.now(timezone.utc).isoformat(),
           "animals": results,
           "A3_feature_causality": all(r["future_truncation_pass"] for r in results.values()),
           "A6_placebo": all(r["placebo_pass"] for r in results.values()),
           "artifact_bitwise": all(r["artifact_bitwise"] for r in results.values()),
           "all_pass": allpass}
    VALIDATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("validate v2: all_pass =", allpass)
    return out


# ------------------------------------------------------------------ score

def action_score(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    fits = json.loads(FIT_OUT.read_text())
    require(fits["protocol_sha256"] == PROTOCOL["sha256"], "fit ledger protocol drift")
    fit_by_subject = {f["subject"]: f for f in fits["animals"]}
    rows = []
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        fitrec = fit_by_subject[subject]
        require(sha256_file(ROOT / fitrec["fit_path"]) == fitrec["fit_sha256"],
                "fit artifact SHA mismatch")
        panel = json.loads((ROOT / fitrec["fit_path"]).read_text())
        eval_counts = load_counts_v1(animal, "eval_counts")
        F_eval, _U, meta = load_inputs(ROOT / animal["artifacts"]["eval_inputs"]["path"])
        row = score_e_input(animal, panel, eval_counts, F_eval, meta)
        row["subject"] = subject
        rows.append(row)
        print(f"[score] {subject}: E_input {row['E_input']:+.5f}", flush=True)
    deltas = [r["E_input"] for r in rows]
    import scipy.stats as sst
    wn = wp = float("nan")
    if len(deltas) >= 5:
        wn = float(sst.wilcoxon(deltas, alternative="less", method="exact").pvalue)
        wp = float(sst.wilcoxon(deltas, alternative="greater", method="exact").pvalue)
    out = {"schema": "magi_hg.m7.score.v2", "protocol_sha256": PROTOCOL["sha256"],
           "scored_at_utc": datetime.now(timezone.utc).isoformat(), "animals": rows,
           "E_input_cohort": {"deltas": deltas, "mean": float(np.mean(deltas)) if deltas else None,
                              "negative_count": sum(1 for x in deltas if x < 0),
                              "wilcoxon_exact_negative_p": wn, "wilcoxon_exact_positive_p": wp,
                              "interpretation": "descriptive baseline only; negative supports input-driven predictive value"},
           "scored": False, "promotion": "none"}
    SCORE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("score v2: E_input per animal:", {r["subject"]: round(r["E_input"], 5) for r in rows})
    return out


# ------------------------------------------------------------------ accept

def action_accept(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    val = json.loads(VALIDATE_OUT.read_text())
    score = json.loads(SCORE_OUT.read_text())
    tests = {}
    cus_ok = [a for a in cust["animals"] if a.get("custodian_pass")]
    tests["custodian_complete"] = len(cus_ok) == len(proto["cohort"])
    tests["A7_data_semantics"] = all(a["a7_data_semantics"]["a7_pass"] for a in cus_ok)
    tests["A3_feature_causality"] = bool(val["A3_feature_causality"])
    tests["A6_placebo"] = bool(val["A6_placebo"])
    tests["artifact_bitwise"] = bool(val["artifact_bitwise"])
    deltas = score["E_input_cohort"]["deltas"]
    tests["E_input_reported"] = len(deltas) == len(proto["cohort"])
    gates_pass = all(tests.values())
    # pre-registered decision rule: I3 refit only if sign-consistent negative in all 7
    sign_consistent_negative = len(deltas) == len(proto["cohort"]) and all(x < 0 for x in deltas)
    decision = {
        "rule": "I3 refit on v2 inputs only if E_input < 0 in all 7 animals (sign-consistency rule)",
        "E_input_negative_count": score["E_input_cohort"]["negative_count"],
        "sign_consistent_negative": sign_consistent_negative,
        "i3_refit_authorized": bool(gates_pass and sign_consistent_negative),
    }
    out = {"schema": "magi_hg.m7.acceptance.v2", "protocol_sha256": PROTOCOL["sha256"],
           "accepted_at_utc": datetime.now(timezone.utc).isoformat(),
           "tests": tests, "m7_0_v2_exit_gate_pass": gates_pass,
           "E_input_summary": score.get("E_input_cohort"),
           "i3_refit_decision": decision,
           "input_set_asymmetry_caveat": proto.get("input_set_asymmetry_caveat"),
           "scored": False, "promotion": "none"}
    ACCEPT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("accept v2: gate_pass =", gates_pass, "i3_refit_authorized =", decision["i3_refit_authorized"])
    return out


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["custodian", "fit", "validate", "score", "accept"])
    ap.add_argument("--cache", default=str(Path.home() / "Library/Caches/magi-hg/ibl-m7-v1"))
    args = ap.parse_args()
    cache = Path(args.cache)
    load_protocol()  # hard-fail on any protocol drift before anything runs
    if args.action == "custodian":
        action_custodian(cache)
    elif args.action == "fit":
        action_fit(cache)
    elif args.action == "validate":
        action_validate(cache)
    elif args.action == "score":
        action_score(cache)
    elif args.action == "accept":
        action_accept(cache)


if __name__ == "__main__":
    main()
