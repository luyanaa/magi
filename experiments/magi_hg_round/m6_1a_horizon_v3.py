"""M6-1A predictive-information-horizon runner v3 (audit revision).

Stages: accept / fit / score / gates / a1 / analyze.
Frozen protocol: results/magi_hg/m6_1a_horizon_v3_protocol.json (SHA pinned
below; refuses to run against any other bytes).  New sibling of
experiments/magi_hg_round/m6_1a_horizon.py — no v2/frozen artifact is ever
modified; outputs land in artifacts/magi_hg/m6_1a_v3/ and
results/magi_hg/m6_1a_horizon_v3_*.

Arms scored: H0, H1, H2, H3, H4, H5N (legacy v2 H5 dropped; see protocol).
Endpoints: J1=H3-H1, J2=H3-H4, J3=H4-H1, J4N=H5N-H3, J5N=H5N-H4.

Usage:
    .venv/bin/python -m experiments.magi_hg_round.m6_1a_horizon_v3 <stage> [args]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats as sst

from . import launch_contract as contract
from . import m6_count_lds_v3 as v3
from . import m6_1_decomposition as m61
from . import m6_plds
from . import m6_1a_machinery_v3 as mach

PROTOCOL_PATH = "results/magi_hg/m6_1a_horizon_v3_protocol.json"
PROTOCOL_SHA256 = "17729a89e50fea64da3525f46687ae2b88ad95d7e01fcb0dce6fee6f332071ed"
OUT_DIR = "artifacts/magi_hg/m6_1a_v3"
RESULTS_DIR = Path("results/magi_hg")
ACCEPTANCE_PATH = "results/magi_hg/m6_1a_horizon_v3_acceptance.json"

COHORT = ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"]
M61_FIT_LEDGER = "results/magi_hg/m6_1_decomposition_v1_fit.json"

RESOLUTIONS = {
    "bin50": {"bin_ms": 50, "dt": 0.05, "lags": 20, "horizon_bins": 40,
              "panel_dirs": {"carried": "artifacts/magi_hg/m6_count_lds_v2",
                             "ext": "artifacts/magi_hg/m6_1_decomposition_v1"},
              "sens": False},
    "bin250": {"bin_ms": 250, "dt": 0.25, "lags": 4, "horizon_bins": 8,
               "panel_dirs": {"carried": "artifacts/magi_hg/m6_count_lds_v2_sens/bin250",
                              "ext": "artifacts/magi_hg/m6_1_decomposition_v1_sens/bin250"},
               "sens": True},
}

ORIGINS_S = v3.ORIGINS_S
N_GRID_MAX = v3.N_GRID_MAX
MC_DRAWS = v3.MC_DRAWS
MC_SEED_BASE = 90601
SEED_STRIDE = 7919

ARM_NAMES = ["H0", "H1", "H2", "H3", "H4", "H5N"]
ENDPOINTS = [
    ("J1_H3_minus_H1", "H3", "H1"),
    ("J2_H3_minus_H4", "H3", "H4"),
    ("J3_H4_minus_H1", "H4", "H1"),
    ("J4N_H5N_minus_H3", "H5N", "H3"),
    ("J5N_H5N_minus_H4", "H5N", "H4"),
]

_fit_ledger_cache = None


def _require(test, reason):
    if not test:
        raise m61.src.IntakeError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol() -> dict:
    p = contract.ROOT / PROTOCOL_PATH
    _require(p.exists(), f"protocol missing {PROTOCOL_PATH}")
    blob = p.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    _require(sha == PROTOCOL_SHA256, f"protocol sha mismatch: {sha} != frozen {PROTOCOL_SHA256}")
    return json.loads(blob)


def fit_ledger() -> dict:
    global _fit_ledger_cache
    if _fit_ledger_cache is None:
        _fit_ledger_cache = json.loads((contract.ROOT / M61_FIT_LEDGER).read_text())
    return _fit_ledger_cache


def panel_dir(subject: str, res: str) -> str:
    carried = subject in m61.CARRIED
    return RESOLUTIONS[res]["panel_dirs"]["carried" if carried else "ext"]


def load_panels(subject: str, res: str):
    d = contract.ROOT / panel_dir(subject, res)
    fit_counts = np.load(d / f"{subject}_fit_counts.npy").astype(np.int64)
    eval_counts = np.load(d / f"{subject}_eval_counts.npy").astype(np.int64)
    return fit_counts, eval_counts


def load_plds_fit(subject: str, res: str):
    """Frozen PLDS P-arm fit for this animal/resolution, SHA-verified."""
    ledger = fit_ledger()
    entry = None
    for a in list(ledger.get("animals", [])) + list(ledger.get("carried_forward", [])):
        if a["subject"] == subject:
            entry = a
            break
    _require(entry is not None, f"no fit-ledger entry for {subject}")
    if res == "bin50":
        fit_path = entry["arms"]["P"]["path"]
        expected_sha = entry["arms"]["P"]["sha256"]
    else:
        fit_path = f"artifacts/magi_hg/m6_1_decomposition_v1_sens/bin250/{subject}_armP_fit.npz"
        expected_sha = None
    p = contract.ROOT / fit_path
    _require(p.exists(), f"missing PLDS fit {fit_path}")
    sha = _sha_file(p)
    if expected_sha is not None:
        _require(sha == expected_sha, f"PLDS fit sha mismatch {subject}")
    npz = np.load(p)
    params = {kk: npz[kk] for kk in npz.files if kk in ("A", "Q", "C", "R", "b", "mu0", "V0", "theta", "r")}
    return params, npz["end_mean"], npz["end_var"], sha, fit_path


def out_dir(res: str) -> Path:
    d = contract.ROOT / OUT_DIR / res
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# fit stage
# ---------------------------------------------------------------------------

def fit_one(subject: str, res: str) -> dict:
    cfg = RESOLUTIONS[res]
    dt, lags = cfg["dt"], cfg["lags"]
    fit_counts, _ = load_panels(subject, res)
    params, end_mean, end_var, fit_sha, fit_path = load_plds_fit(subject, res)

    H = cfg["horizon_bins"]
    ewma = mach.ewma_select_halflife(fit_counts, dt)
    glm = mach.fit_direct_multistep(fit_counts, dt, lags, H)
    h5n = mach.fit_h5n_direct(fit_counts, params, dt, lags, H)

    d = out_dir(res)
    npz_path = d / f"{subject}_m61a_fits.npz"
    np.savez_compressed(
        npz_path,
        ewma_alpha=ewma["alpha"], ewma_mubar=ewma["mubar"], ewma_halflife=ewma["halflife_s"],
        glm_a=glm["a"], glm_W=glm["W"], glm_converged=glm["converged"],
        h5n_W=h5n["W"], h5n_converged=h5n["converged"],
    )
    meta = {
        "subject": subject, "resolution": res, "dt": dt, "lags": lags,
        "created_utc": _now(), "protocol_sha256": PROTOCOL_SHA256,
        "plds_fit_path": fit_path, "plds_fit_sha256": fit_sha,
        "artifact": str(npz_path.relative_to(contract.ROOT)),
        "ewma_halflife_s": ewma["halflife_s"].tolist(),
        "glm_converged": glm["converged"].tolist(),
        "h5n_converged": h5n["converged"].tolist(),
        "h5n_min_origin": int(h5n["min_origin"]),
        "h5n_fit_rows_per_unit_lag0": int(fit_counts.shape[0] - h5n["min_origin"]),
    }
    (d / f"{subject}_m61a_fitmeta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def stage_fit(res: str, subjects: list[str] | None = None) -> dict:
    proto = load_protocol()
    out = {"schema": "magi_hg.m6_1a.fit.v3", "protocol_sha256": PROTOCOL_SHA256,
           "started_utc": _now(), "resolution": res, "animals": []}
    for subj in (subjects or COHORT):
        t0 = time.time()
        meta = fit_one(subj, res)
        meta["fit_seconds"] = round(time.time() - t0, 2)
        out["animals"].append(meta)
        print(f"[fit] {subj} {res} done in {meta['fit_seconds']}s", flush=True)
    path = contract.ROOT / RESULTS_DIR / f"m6_1a_horizon_v3_fit_{res}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)
    return out


# ---------------------------------------------------------------------------
# scoring core
# ---------------------------------------------------------------------------

def _per_origin_indices(res: str, fit_bins: int):
    bps = 20 if res == "bin50" else 4
    return [(oi, origin, origin * bps - fit_bins) for oi, origin in enumerate(ORIGINS_S)]


def score_one(subject: str, res: str) -> dict:
    """Per-lag multi-horizon scoring of all M6-1A v3 arms for one animal."""
    proto = load_protocol()
    cfg = RESOLUTIONS[res]
    dt, lags, H = cfg["dt"], cfg["lags"], cfg["horizon_bins"]
    fit_counts, eval_counts = load_panels(subject, res)
    fit_bins = fit_counts.shape[0]
    n_units = eval_counts.shape[1]
    params, end_mean, end_var, fit_sha, fit_path = load_plds_fit(subject, res)
    fam = "poisson"

    fits = np.load(out_dir(res) / f"{subject}_m61a_fits.npz")
    ewma_alpha, ewma_mubar = fits["ewma_alpha"], fits["ewma_mubar"]
    glm_a, glm_W = fits["glm_a"], fits["glm_W"]
    h5n_W = fits["h5n_W"]

    # ---------- shared online filtering (P arm) up to latest origin
    idx_triples = _per_origin_indices(res, fit_bins)
    hist_full = np.vstack([fit_counts, eval_counts])
    _, _, sm, sP = m6_plds._filter_history(hist_full.astype(np.float64), params, fam, dt,
                                           return_series=True)

    # ---------- history features over fit+eval history (direct prediction)
    Xfull = mach.build_history_features(hist_full, lags)  # (Ttot, n, lags)

    # ---------- EWMA states over fit+eval history
    Sall = mach.ewma_states(hist_full, ewma_alpha, ewma_mubar)

    # ---------- static arms
    sl_pmf = m61._sl_pmf(params, fam, dt, seed=9176)
    h0_pmf = v3.poisson_homogeneous_pmf(fit_counts.mean(axis=0) / dt, dt, N_GRID_MAX)

    store = {a: np.zeros((len(idx_triples), H)) for a in ARM_NAMES}
    store_units = {a: np.zeros((len(idx_triples), H, n_units)) for a in ("H1", "H3", "H4", "H5N")}
    bps = 20 if res == "bin50" else 4
    h1s = int(round(1.0 / dt))
    acc_h0 = np.zeros((len(idx_triples), n_units))
    acc_h2 = np.zeros((len(idx_triples), n_units))
    acc_h3 = np.zeros((len(idx_triples), n_units))

    for oi, origin, r0 in idx_triples:
        obs_rows = eval_counts[r0:r0 + H]  # (H, n)
        capped_obs = np.minimum(obs_rows, N_GRID_MAX)
        state_idx = fit_bins + r0 - 1
        seed = MC_SEED_BASE + oi * SEED_STRIDE

        # H0 exact constant
        nll_h0 = np.zeros((H, n_units))
        for b in range(H):
            nll_h0[b] = -np.log(h0_pmf[np.arange(n_units), capped_obs[b]])
            if b < h1s:
                acc_h0[oi] += nll_h0[b]
        store["H0"][oi] = nll_h0.mean(axis=1)

        # H1 exact EWMA
        s_origin = Sall[state_idx]
        nll_h1 = mach.ewma_predict_nll(s_origin, ewma_alpha, ewma_mubar, obs_rows, dt, N_GRID_MAX)
        store["H1"][oi] = nll_h1.mean(axis=1)
        store_units["H1"][oi] = nll_h1

        # H2 static latent
        nll_h2 = np.zeros((H, n_units))
        for b in range(H):
            nll_h2[b] = -np.log(np.maximum(sl_pmf[np.arange(n_units), capped_obs[b]], 1e-300))
            if b < h1s:
                acc_h2[oi] += nll_h2[b]
        store["H2"][oi] = nll_h2.mean(axis=1)

        # H3 frozen PLDS, MC mixture integration, rollout to H bins (unchanged)
        m0o = sm[state_idx]
        P0o = sP[state_idx]
        res_p = m6_plds.predictive_count_pmf(
            {"params": params, "z_mean": m0o[None, :], "z_var": P0o[None, :, :], "arm": fam, "dt": dt},
            None, H, N_GRID_MAX, seed, MC_DRAWS)
        nll_h3 = np.zeros((H, n_units))
        for b in range(H):
            nll_h3[b] = -np.log(np.maximum(res_p[b, np.arange(n_units), capped_obs[b]], 1e-300))
            if b < h1s:
                acc_h3[oi] += nll_h3[b]
        store["H3"][oi] = nll_h3.mean(axis=1)
        store_units["H3"][oi] = nll_h3

        # H4 direct multistep exact prediction (unchanged)
        x_origin = Xfull[state_idx + 1]  # history features at origin bin (counts strictly before it)
        nll_h4 = mach.direct_multistep_nll(glm_a, glm_W, x_origin, obs_rows, dt, N_GRID_MAX)
        store["H4"][oi] = nll_h4.mean(axis=1)
        store_units["H4"][oi] = nll_h4

        # H5N nested latent+history, MC mixture with same draws/seed as H3, beta.x shift
        res_h5n = mach.h5n_predictive_pmf(params, h5n_W, m0o, P0o, x_origin, dt,
                                          H, N_GRID_MAX, seed, MC_DRAWS)
        nll_h5n = np.zeros((H, n_units))
        for b in range(H):
            nll_h5n[b] = -np.log(np.maximum(res_h5n[b, np.arange(n_units), capped_obs[b]], 1e-300))
        store["H5N"][oi] = nll_h5n.mean(axis=1)
        store_units["H5N"][oi] = nll_h5n

        if (oi + 1) % 12 == 0 or oi == 0:
            print(f"  [{subject}/{res}] origin {oi+1}/{len(idx_triples)}", flush=True)

    h2s = int(round(2.0 / dt))
    acc = {"H0": acc_h0, "H2": acc_h2, "H3": acc_h3}
    summary = {"subject": subject, "resolution": res, "n_units": int(n_units),
               "protocol_sha256": PROTOCOL_SHA256,
               "arms": {}, "created_utc": _now()}
    for a in ARM_NAMES:
        lag_mean = store[a].mean(axis=0)
        if a in acc:
            per_origin_1s = ((acc[a] / h1s).mean(axis=1)).tolist()
        else:
            per_origin_1s = (store[a][:, :h1s].mean(axis=1)).tolist()
        summary["arms"][a] = {
            "mean_nll_1s": float(np.mean(per_origin_1s)),
            "mean_nll_2s": float(store[a][:, :h2s].mean()),
            "per_origin_mean_nll_1s": per_origin_1s,
            "per_lag_risk": lag_mean.tolist(),
        }
    summary["endpoints"] = {}
    for name, aa, bb in ENDPOINTS:
        summary["endpoints"][name] = {
            "delta_1s": float(summary["arms"][aa]["mean_nll_1s"] - summary["arms"][bb]["mean_nll_1s"]),
            "delta_2s": float(summary["arms"][aa]["mean_nll_2s"] - summary["arms"][bb]["mean_nll_2s"]),
        }

    d = out_dir(res)
    np.savez_compressed(d / f"{subject}_m61a_scores.npz",
                        **{f"lagmean_{a}": store[a] for a in ARM_NAMES},
                        **{f"unit_{a}": store_units[a] for a in store_units})
    (d / f"{subject}_m61a_scoresummary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---------------------------------------------------------------------------
# gates: A1 bitwise reuse, B0 beta=0 bitwise reduction
# ---------------------------------------------------------------------------

def gate_a1(res: str, subjects: list[str]) -> dict:
    """Bitwise reuse acceptance: H3/H2/H0 1s scores must match the archived
    M6-1 chain bit-exactly.  Runs AFTER scoring outputs exist."""
    if res != "bin50":
        return {"gate": "A1", "resolution": res, "status": "skipped-nonprimary",
                "protocol_sha256": PROTOCOL_SHA256}
    archived = json.loads((contract.ROOT / "results/magi_hg/m6_1_decomposition_v1_results.json").read_text())
    arch = {a["subject"]: a for a in archived["animals"]}
    rows = []
    ok = True
    for subj in subjects:
        summ = json.loads((out_dir(res) / f"{subj}_m61a_scoresummary.json").read_text())
        got = np.array(summ["arms"]["H3"]["per_origin_mean_nll_1s"])
        ref = np.array(arch[subj]["arms"]["P"]["mean_nll_per_origin"])
        d_p = float(np.max(np.abs(got - ref)))
        got2 = np.array(summ["arms"]["H2"]["per_origin_mean_nll_1s"])
        ref2 = np.array(arch[subj]["arms"]["SL_P"]["mean_nll_per_origin"])
        d_sl = float(np.max(np.abs(got2 - ref2)))
        got0 = np.array(summ["arms"]["H0"]["per_origin_mean_nll_1s"])
        ref0 = np.array(arch[subj]["arms"]["H0"]["mean_nll_per_origin"])
        d_h0 = float(np.max(np.abs(got0 - ref0)))
        rows.append({"subject": subj, "maxdiff_P": d_p, "maxdiff_SL_P": d_sl, "maxdiff_H0": d_h0})
        ok = ok and (d_p == 0.0) and (d_sl == 0.0) and (d_h0 == 0.0)
    return {"gate": "A1", "resolution": res, "protocol_sha256": PROTOCOL_SHA256,
            "status": "pass" if ok else "FAIL", "rows": rows}


def stage_accept(subject: str = "CSH_ZAD_025", res: str = "bin50") -> dict:
    """B0 acceptance: beta forced to zero -> H5N pmf bitwise equals H3 pmf."""
    proto = load_protocol()
    cfg = RESOLUTIONS[res]
    dt, lags, H = cfg["dt"], cfg["lags"], cfg["horizon_bins"]
    fit_counts, eval_counts = load_panels(subject, res)
    params, end_mean, end_var, fit_sha, fit_path = load_plds_fit(subject, res)
    fit_bins = fit_counts.shape[0]
    hist_full = np.vstack([fit_counts, eval_counts])
    _, _, sm, sP = m6_plds._filter_history(hist_full.astype(np.float64), params, "poisson", dt,
                                           return_series=True)
    Xfull = mach.build_history_features(hist_full, lags)
    idx_triples = _per_origin_indices(res, fit_bins)
    rows = []
    all_eq = True
    maxdiff_all = 0.0
    for oi, origin, r0 in idx_triples:
        state_idx = fit_bins + r0 - 1
        seed = MC_SEED_BASE + oi * SEED_STRIDE
        out = mach.accept_h5n_beta0_bitwise(params, sm[state_idx], sP[state_idx],
                                            Xfull[state_idx + 1], dt, H, N_GRID_MAX,
                                            seed, MC_DRAWS)
        rows.append({"origin_index": int(oi), "origin_s": int(origin), "seed": int(seed),
                     "bitwise_equal": bool(out["bitwise_equal"]),
                     "max_abs_diff": float(out["max_abs_diff"])})
        all_eq = all_eq and bool(out["bitwise_equal"])
        maxdiff_all = max(maxdiff_all, float(out["max_abs_diff"]))
    doc = {"schema": "magi_hg.m6_1a.acceptance.v3",
           "protocol_sha256": PROTOCOL_SHA256, "created_utc": _now(),
           "gate": "B0_beta0_bitwise_reduction",
           "subject": subject, "resolution": res,
           "plds_fit_path": fit_path, "plds_fit_sha256": fit_sha,
           "n_origins_checked": len(rows),
           "all_origins_bitwise_equal": bool(all_eq),
           "max_abs_diff": float(maxdiff_all),
           "status": "pass" if all_eq else "FAIL",
           "comparison": "H5N h5n_predictive_pmf with W_h=zeros vs frozen "
                         "m6_plds.predictive_count_pmf, same origin state/seed/mc_draws",
           "rows": rows}
    path = contract.ROOT / ACCEPTANCE_PATH
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"[accept] B0 {subject} {res}: {doc['status']} "
          f"(origins={len(rows)}, max_abs_diff={maxdiff_all}) -> {path}", flush=True)
    return doc


def stage_gates() -> dict:
    proto = load_protocol()
    out = {"schema": "magi_hg.m6_1a.gates.v3", "protocol_sha256": PROTOCOL_SHA256,
           "created_utc": _now(), "gates": {}}
    path = contract.ROOT / RESULTS_DIR / "m6_1a_horizon_v3_gates.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)
    return out


def stage_a1(res: str, subjects: list[str] | None = None) -> dict:
    g = gate_a1(res, subjects or COHORT)
    print("A1:", g["status"])
    for r in g.get("rows", []):
        print(" ", r)
    if res != "bin50":
        # non-primary resolutions are skipped by design; never overwrite the
        # bin50 A1 acceptance entry in the gates document
        return g
    gp = contract.ROOT / RESULTS_DIR / "m6_1a_horizon_v3_gates.json"
    if gp.exists():
        doc = json.loads(gp.read_text())
    else:
        doc = {"schema": "magi_hg.m6_1a.gates.v3", "protocol_sha256": PROTOCOL_SHA256, "gates": {}}
    doc["protocol_sha256"] = PROTOCOL_SHA256
    doc["gates"]["A1"] = g
    gp.write_text(json.dumps(doc, indent=1) + "\n")
    return g


# ---------------------------------------------------------------------------
# analyze stage
# ---------------------------------------------------------------------------

def _endpoint_stats(per_animal: dict) -> dict:
    vals = np.array([float(v) for v in per_animal.values()], dtype=np.float64)
    nz = vals[vals != 0.0]
    n = len(nz)
    if n > 0:
        p_neg = float(sst.wilcoxon(nz, alternative="less", method="exact").pvalue)
        p_pos = float(sst.wilcoxon(nz, alternative="greater", method="exact").pvalue)
        ranks = sst.rankdata(np.abs(nz))
        wplus = float(np.sum(ranks[nz > 0]))
    else:
        p_neg = 1.0
        p_pos = 1.0
        wplus = 0.0
    return {
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "n_neg": int(np.sum(vals < 0)),
        "n_pos": int(np.sum(vals > 0)),
        "Wplus": wplus,
        "p_neg": p_neg,
        "p_pos": p_pos,
        "per_animal": per_animal,
    }


def stage_analyze() -> dict:
    proto = load_protocol()
    doc = {"schema": "magi_hg.m6_1a.analysis.v3", "protocol_sha256": PROTOCOL_SHA256,
           "created_utc": _now(), "cohort": COHORT, "per_lag": {}}
    sums = {}
    for res in ("bin50", "bin250"):
        summ = {}
        for subj in COHORT:
            p = out_dir(res) / f"{subj}_m61a_scoresummary.json"
            _require(p.exists(), f"missing score summary {p}")
            summ[subj] = json.loads(p.read_text())
        sums[res] = summ
        res_doc = {}
        for name, aa, bb in ENDPOINTS:
            pa_1s = {s: float(summ[s]["endpoints"][name]["delta_1s"]) for s in COHORT}
            pa_2s = {s: float(summ[s]["endpoints"][name]["delta_2s"]) for s in COHORT}
            res_doc[name] = {
                "delta_1s": _endpoint_stats(pa_1s),
                "delta_2s": _endpoint_stats(pa_2s),
            }
        doc[res] = res_doc
        # mean per-lag risk differences across animals
        pl = {}
        for label, aa, bb in [("J1_H3_minus_H1", "H3", "H1"),
                              ("J2_H3_minus_H4", "H3", "H4"),
                              ("J3_H4_minus_H1", "H4", "H1"),
                              ("J4N_H5N_minus_H3", "H5N", "H3"),
                              ("J5N_H5N_minus_H4", "H5N", "H4")]:
            arr = np.array([np.array(summ[s]["arms"][aa]["per_lag_risk"])
                            - np.array(summ[s]["arms"][bb]["per_lag_risk"]) for s in COHORT])
            pl[label] = arr.mean(axis=0).tolist()
        doc["per_lag"][res] = pl
    # primary decision rule at bin50 / 1s
    dec = {}
    for name in ("J1_H3_minus_H1", "J2_H3_minus_H4"):
        st = doc["bin50"][name]["delta_1s"]
        dec[name] = {
            "p_neg": st["p_neg"], "n_neg": st["n_neg"], "median": st["median"],
            "negative_support": bool(st["p_neg"] <= 0.05 and st["n_neg"] >= 6),
        }
    doc["decision"] = {"resolution": "bin50", "horizon": "1s", "endpoints": dec,
                       "promotion": "no_promotion (scored=false)"}
    path = contract.ROOT / RESULTS_DIR / "m6_1a_horizon_v3_analysis.json"
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", path)
    return doc


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "gates", "a1", "accept", "score", "analyze"])
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()
    if ns.stage == "fit":
        res = ns.args[0] if ns.args else "bin50"
        subjects = ns.args[1:] or None
        stage_fit(res, subjects)
    elif ns.stage == "gates":
        stage_gates()
    elif ns.stage == "a1":
        res = ns.args[0] if ns.args else "bin50"
        stage_a1(res)
    elif ns.stage == "accept":
        res = ns.args[0] if ns.args else "bin50"
        subject = ns.args[1] if len(ns.args) > 1 else "CSH_ZAD_025"
        stage_accept(subject, res)
    elif ns.stage == "score":
        res = ns.args[0]
        subject = ns.args[1]
        t0 = time.time()
        score_one(subject, res)
        print(f"[score] {subject} {res} done in {time.time()-t0:.1f}s", flush=True)
    elif ns.stage == "analyze":
        stage_analyze()


if __name__ == "__main__":
    main()
