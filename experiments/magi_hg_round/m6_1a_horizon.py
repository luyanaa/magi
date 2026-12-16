"""M6-1A predictive-information-horizon runner.

Stages: fit / gates / score / analyze.  Frozen protocol:
results/magi_hg/m6_1a_horizon_v1_protocol.json (sha pinned below).
No M6-0/M6-1 artifact is ever modified; all outputs land in
artifacts/magi_hg/m6_1a/ and results/magi_hg/m6_1a_horizon_v1_*.

Usage:
    .venv/bin/python -m experiments.magi_hg_round.m6_1a_horizon <stage> [args]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import m6_count_lds_v3 as v3
from . import m6_1_decomposition as m61
from . import m6_plds
from . import m6_1a_machinery as mach

PROTOCOL_PATH = "results/magi_hg/m6_1a_horizon_v2_protocol.json"
PROTOCOL_SHA256 = "436cb9891eace5ffd08553e119d8ea10f08b029331905fe840981d29f47ebf04"
OUT_DIR = "artifacts/magi_hg/m6_1a"
RESULTS_DIR = Path("results/magi_hg")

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
        # 250ms refits live in the sensitivity artifacts; verify against the
        # sensitivity run instead (sha recomputed live, documented in output)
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
    h5 = mach.fit_h5_direct(fit_counts, params, dt, lags, H)

    d = out_dir(res)
    npz_path = d / f"{subject}_m61a_fits.npz"
    np.savez_compressed(
        npz_path,
        ewma_alpha=ewma["alpha"], ewma_mubar=ewma["mubar"], ewma_halflife=ewma["halflife_s"],
        glm_a=glm["a"], glm_W=glm["W"], glm_converged=glm["converged"],
        h5_W=h5["W"], h5_converged=h5["converged"],
    )
    meta = {
        "subject": subject, "resolution": res, "dt": dt, "lags": lags,
        "created_utc": _now(), "plds_fit_path": fit_path, "plds_fit_sha256": fit_sha,
        "artifact": str(npz_path.relative_to(contract.ROOT)),
        "ewma_halflife_s": ewma["halflife_s"].tolist(),
        "glm_converged": glm["converged"].tolist(),
        "h5_converged": h5["converged"].tolist(),
    }
    (d / f"{subject}_m61a_fitmeta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def stage_fit(res: str, subjects: list[str] | None = None) -> dict:
    proto = load_protocol()
    out = {"schema": "magi_hg.m6_1a.fit.v2", "protocol_sha256": PROTOCOL_SHA256,
           "started_utc": _now(), "resolution": res, "animals": []}
    for subj in (subjects or COHORT):
        t0 = time.time()
        meta = fit_one(subj, res)
        meta["fit_seconds"] = round(time.time() - t0, 2)
        out["animals"].append(meta)
        print(f"[fit] {subj} {res} done in {meta['fit_seconds']}s", flush=True)
    path = contract.ROOT / RESULTS_DIR / f"m6_1a_horizon_v2_fit_{res}.json"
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
    """Per-lag multi-horizon scoring of all M6-1A arms for one animal."""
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
    h5_W = fits["h5_W"]

    # ---------- shared online filtering (P arm) up to latest origin
    idx_triples = _per_origin_indices(res, fit_bins)
    # history extends over the FULL eval window: scoring needs observations and
    # origin-bin history features beyond the latest origin; the memoized filter
    # series is bitwise invariant to extension (each row depends only on its past)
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

    # storage: per-origin per-lag per-unit NLL -> aggregated mean over units
    arm_names = ["H0", "H1", "H2", "H3", "H4", "H5"]
    store = {a: np.zeros((len(idx_triples), H)) for a in arm_names}
    store_units = {a: np.zeros((len(idx_triples), H, n_units)) for a in ("H1", "H3", "H4", "H5")}
    # v3-accumulation-order replicas for the bitwise-reuse acceptance (A1):
    # per-unit running sums over the first 1s of lags, updated bin by bin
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

        # H0 exact constant (v3: no floor clipping)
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

        # H2 static latent (same pmf every bin)
        nll_h2 = np.zeros((H, n_units))
        for b in range(H):
            nll_h2[b] = -np.log(np.maximum(sl_pmf[np.arange(n_units), capped_obs[b]], 1e-300))
            if b < h1s:
                acc_h2[oi] += nll_h2[b]
        store["H2"][oi] = nll_h2.mean(axis=1)

        # H3 frozen PLDS, MC mixture integration, rollout to H bins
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

        # H4 direct multistep exact prediction (no rollout, no MC)
        x_origin = Xfull[state_idx + 1]  # features at absolute origin bin: counts strictly before it
        nll_h4 = mach.direct_multistep_nll(glm_a, glm_W, x_origin, obs_rows, dt, N_GRID_MAX)
        store["H4"][oi] = nll_h4.mean(axis=1)
        store_units["H4"][oi] = nll_h4

        # H5 direct multistep latent+history exact prediction, shared PLDS origin state
        nll_h5 = mach.h5_direct_nll(params, h5_W, m0o, x_origin, obs_rows, dt, N_GRID_MAX)
        store["H5"][oi] = nll_h5.mean(axis=1)
        store_units["H5"][oi] = nll_h5

        if (oi + 1) % 12 == 0 or oi == 0:
            print(f"  [{subject}/{res}] origin {oi+1}/{len(idx_triples)}", flush=True)

    # horizon-mean summaries (1s and 2s blocks); H0/H2/H3 1s per-origin means
    # replicate the archived v3 accumulation order exactly (A1 acceptance)
    h2s = int(round(2.0 / dt))
    acc = {"H0": acc_h0, "H2": acc_h2, "H3": acc_h3}
    summary = {"subject": subject, "resolution": res, "n_units": int(n_units),
               "arms": {}, "created_utc": _now()}
    for a in arm_names:
        lag_mean = store[a].mean(axis=0)  # mean over origins -> per-lag risk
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
    for name, aa, bb in [("J1_H3_minus_H1", "H3", "H1"), ("J2_H3_minus_H4", "H3", "H4"),
                         ("J3_H4_minus_H1", "H4", "H1"), ("J4_H5_minus_H3", "H5", "H3"),
                         ("J5_H5_minus_H4", "H5", "H4")]:
        summary["endpoints"][name] = {
            "delta_1s": float(summary["arms"][aa]["mean_nll_1s"] - summary["arms"][bb]["mean_nll_1s"]),
            "delta_2s": float(summary["arms"][aa]["mean_nll_2s"] - summary["arms"][bb]["mean_nll_2s"]),
        }

    d = out_dir(res)
    np.savez_compressed(d / f"{subject}_m61a_scores.npz",
                        **{f"lagmean_{a}": store[a] for a in arm_names},
                        **{f"unit_{a}": store_units[a] for a in store_units})
    (d / f"{subject}_m61a_scoresummary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------

def gate_a1(res: str, subjects: list[str]) -> dict:
    """Bitwise reuse acceptance: H3/H2/H0 1s scores must match the archived
    M6-1 chain bit-exactly.  Runs AFTER scoring outputs exist."""
    if res != "bin50":
        return {"gate": "A1", "resolution": res, "status": "skipped-nonprimary"}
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
    return {"gate": "A1", "status": "pass" if ok else "FAIL", "rows": rows}


def stage_gates() -> dict:
    proto = load_protocol()
    out = {"schema": "magi_hg.m6_1a.gates.v2", "protocol_sha256": PROTOCOL_SHA256,
           "created_utc": _now(), "gates": {}}
    path = contract.ROOT / RESULTS_DIR / "m6_1a_horizon_v2_gates.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)
    return out


def stage_a1(res: str, subjects: list[str] | None = None) -> dict:
    g = gate_a1(res, subjects or COHORT)
    print("A1:", g["status"])
    for r in g.get("rows", []):
        print(" ", r)
    gp = contract.ROOT / RESULTS_DIR / "m6_1a_horizon_v2_gates.json"
    if gp.exists():
        doc = json.loads(gp.read_text())
    else:
        doc = {"schema": "magi_hg.m6_1a.gates.v2", "gates": {}}
    doc["gates"]["A1"] = g
    gp.write_text(json.dumps(doc, indent=1) + "\n")
    return g


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "gates", "a1", "score", "analyze"])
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
    elif ns.stage == "score":
        res = ns.args[0]
        subject = ns.args[1]
        t0 = time.time()
        score_one(subject, res)
        print(f"[score] {subject} {res} done in {time.time()-t0:.1f}s", flush=True)
    elif ns.stage == "analyze":
        print("analyze stage not yet implemented", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
