"""Wave-1 chain C: P2-Cross-history — static covariation vs dynamic latent
vs directed cross-history attribution.

New arms on top of the frozen P2 co-smoothing scoring surface:
  C5 static-factor: rank-4 PCA instantaneous covariation. Probe unit j
    prediction uses only the LATEST pre-origin cross-sectional snapshot
    factors (leave-one-out), no temporal integration, plus own history.
  C6 cross-lowrank-GLM: own history + rank-4 cross-unit lagged-count
    features (PCA basis on lagged counts, 4 lags), directed cross-history
    without shared latent.

Protocol: results/magi_hg/wave1_protocol.json SHA pinned in PROTOCOL_SHA256.
scored=false, promotion="none".  No frozen file modified; machinery imported
read-only.

CLI:
  python -m experiments.magi_hg_round.wave1_cross_history real-cell <animal>
  python -m experiments.magi_hg_round.wave1_cross_history sim-cell <truth> <seed>
  python -m experiments.magi_hg_round.wave1_cross_history aggregate
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import gammainc, gammaln

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_1a_machinery_v3 as mach
from experiments.magi_hg_round import m6_1a_horizon_v3 as hv3
from experiments.magi_hg_round import p2_cosmoothing as p2

PROTOCOL_PATH = "results/magi_hg/wave1_protocol.json"
PROTOCOL_SHA256 = "93afee99ddee88ff2e61b477e72e03e3212fb7db29dc8c4f658985a56369917c"
CELL_DIR = "results/magi_hg/wave1_cross_history_cells"
SCORE_PATH = "results/magi_hg/wave1_cross_history_score.json"

ANIMALS = p2.ANIMALS
SIM_SEEDS = p2.SIM_SEEDS
SIM_TRUTHS = ("S_PLDS", "S_INDDRIFT")
DT = 0.25
LAGS = 4
HORIZON = 8
N_GRID = 200
RANK = 4
RIDGE_GRID = (1.0, 10.0, 100.0)
CEILING = 2e-4


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def verify_protocol():
    sha = _sha_file(contract.ROOT / PROTOCOL_PATH)
    _require(sha == PROTOCOL_SHA256,
             f"wave1 protocol sha mismatch: {sha} != {PROTOCOL_SHA256}")
    return sha


# ---------------------------------------------------------------------------
# Poisson NLL with v3 cap semantics (mirrors mach._poisson_nll_capped; the
# frozen helper is private so we re-implement bit-identically here)
# ---------------------------------------------------------------------------

def poisson_nll_capped(mu, capped_obs, n_grid_max):
    mu = np.maximum(mu, 1e-12)
    pmf = np.exp(capped_obs * np.log(mu) - mu - gammaln(capped_obs + 1.0))
    edge = capped_obs == n_grid_max
    if np.any(edge):
        pmf = np.where(edge, gammainc(n_grid_max, mu), pmf)
    return -np.log(np.maximum(pmf, 1e-300))


# ---------------------------------------------------------------------------
# rank-4 PCA basis (fit window only) and feature series
# ---------------------------------------------------------------------------

def fit_pca_basis(Yfit):
    """PCA on centered log1p counts of the FIT window only.

    Returns dict with mean vector mu (n,), basis B (n, RANK) top-RANK right
    singular vectors (columns), and explained variance for the record.
    """
    X = np.log1p(Yfit.astype(np.float64))
    mu = X.mean(axis=0)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    B = Vt[:RANK].T.copy()  # (n, RANK)
    ev = (S ** 2) / max(S.shape[0] - 1, 1)
    return {"mu": mu, "B": B, "explained_variance": ev[:RANK].copy(),
            "total_variance": float(ev.sum())}


def factor_series(hist_full, basis):
    """F(t) = (log1p(y(t)) - mu) @ B over the full panel; (Ttot, RANK)."""
    X = np.log1p(hist_full.astype(np.float64)) - basis["mu"]
    return X @ basis["B"]


def cross_lag_series(hist_full, basis, lags):
    """G[l](t) = x(t - l) @ B with x = centered log1p counts, l in 1..lags.

    Returns (Ttot, lags*RANK) with block layout [lag1 | lag2 | ...].
    Zero padding before panel start.
    """
    X = np.log1p(hist_full.astype(np.float64)) - basis["mu"]
    Ttot = X.shape[0]
    out = np.zeros((Ttot, lags * RANK), dtype=np.float64)
    Xb = X @ basis["B"]  # (Ttot, RANK)
    for l in range(1, lags + 1):
        out[l:, (l - 1) * RANK:l * RANK] = Xb[:-l]
    return out


def cross_lag_series_loo(hist_full, basis, lags, j):
    """LOO version of cross_lag_series: probe unit j's linear contribution
    removed exactly (projection is linear).  G_loo[l](t) =
    (x(t-l) - x_j(t-l) e_j) @ B = cross_lag_series - shifted outer product.
    """
    full = cross_lag_series(hist_full, basis, lags)
    xj = np.log1p(hist_full[:, j].astype(np.float64)) - basis["mu"][j]
    Ttot = len(xj)
    correction = np.zeros_like(full)
    Brow = basis["B"][j]
    for l in range(1, lags + 1):
        correction[l:, (l - 1) * RANK:l * RANK] = np.outer(xj[:-l], Brow)
    return full - correction


def loo_remove(F, x_self_row, B_row):
    """Exact leave-one-out removal of unit j's linear contribution.

    F(t) = sum_i x_i(t) B[i]; removing unit j: F - x_j(t) * B[j].
    x_self_row: (Ttot,) centered log1p of unit j; B_row: (RANK,).
    """
    return F - np.outer(x_self_row, B_row)


# ---------------------------------------------------------------------------
# arm fitting: per (horizon h, heldout unit j) ridge Poisson with inner CV
# ---------------------------------------------------------------------------

def _fit_one(Xrows, tgt, logdt):
    """Inner-CV ridge selection over RIDGE_GRID then final fit on all rows.

    Rows are time-ordered; halves split contiguously.  Returns dict with
    intercept/coef/lambda/converged.
    """
    R = Xrows.shape[0]
    half = R // 2
    X1, y1 = Xrows[:half], tgt[:half]
    X2, y2 = Xrows[half:], tgt[half:]
    off1 = np.full(X1.shape[0], logdt)
    off2 = np.full(X2.shape[0], logdt)
    best = None
    for lam in RIDGE_GRID:
        a, w, conv = mach.fit_poisson_ridge(X1, y1, lam, fit_intercept=True,
                                            offset=off1)
        eta = a + X2 @ w + off2
        mu = np.exp(np.clip(eta, -30.0, 30.0))
        nll = float((mu - y2 * np.clip(eta, -30, 30)).mean())
        if best is None or nll < best["nll"]:
            best = {"lam": lam, "nll": nll}
    lam = best["lam"]
    a, w, conv = mach.fit_poisson_ridge(
        Xrows, tgt, lam, fit_intercept=True,
        offset=np.full(R, logdt))
    return {"intercept": float(a), "coef": np.asarray(w, dtype=np.float64),
            "lambda": float(lam), "converged": bool(conv)}


def fit_arm(Yfit, basis, arm, j, horizon, lags, dt):
    """Fit C5/C6 for heldout unit j.  Returns per-horizon coefficient arrays.

    C5 features: [own lags (lags,) | instantaneous LOO factors at t-1 (RANK,)]
    C6 features: [own lags (lags,) | cross-lag factors (lags*RANK,)]
    Training rows t in [0, T - h); target y_j(t + h); feature snapshot uses
    counts strictly before t (same discipline as fit_direct_multistep).
    """
    T, n = Yfit.shape
    Xown = mach.build_history_features(Yfit, lags)  # (T, n, lags)
    Ffit = factor_series(Yfit, basis)               # (T, RANK)
    xj_centered = np.log1p(Yfit[:, j].astype(np.float64)) - basis["mu"][j]
    Floo = loo_remove(Ffit, xj_centered, basis["B"][j])
    Glag = cross_lag_series_loo(Yfit, basis, lags, j)  # (T, lags*RANK), probe removed
    logdt = np.log(dt)

    p_cross = RANK if arm == "C5" else lags * RANK
    p = lags + p_cross
    a = np.zeros(horizon)
    W = np.zeros((horizon, p))
    conv = np.zeros(horizon, dtype=bool)
    lam_used = np.zeros(horizon)
    for h in range(horizon):
        rows = np.arange(0, T - h)
        tgt = Yfit[rows + h, j].astype(np.float64)
        own = Xown[rows, j, :]
        if arm == "C5":
            # instantaneous snapshot at t-1: Floo[t-1]; t=0 -> zero pad
            Fsnap = np.zeros((len(rows), RANK))
            valid = rows >= 1
            Fsnap[valid] = Floo[rows[valid] - 1]
            Xr = np.concatenate([own, Fsnap], axis=1)
        else:
            Xr = np.concatenate([own, Glag[rows]], axis=1)
        fit = _fit_one(Xr, tgt, logdt)
        a[h] = fit["intercept"]
        W[h] = fit["coef"]
        conv[h] = fit["converged"]
        lam_used[h] = fit["lambda"]
    return {"a": a, "W": W, "converged": conv, "lambda": lam_used}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def score_arm(hist_full, basis, arm, j, fit, origins_r0, lags, dt, horizon,
              n_grid):
    """NLL (O, horizon) for heldout unit j at the given absolute origins."""
    Ttot, n = hist_full.shape
    Xown = mach.build_history_features(hist_full, lags)
    Ffull = factor_series(hist_full, basis)
    xj_centered = np.log1p(hist_full[:, j].astype(np.float64)) - basis["mu"][j]
    Floo = loo_remove(Ffull, xj_centered, basis["B"][j])
    Glag = cross_lag_series_loo(hist_full, basis, lags, j)
    logdt = np.log(dt)

    O = len(origins_r0)
    out = np.zeros((O, horizon), dtype=np.float64)
    for oi, r0 in enumerate(origins_r0):
        r0 = int(r0)
        obs = hist_full[r0:r0 + horizon, j].astype(np.float64)
        capped = np.minimum(obs, int(n_grid))
        own = Xown[r0, j, :]  # counts strictly before r0
        if arm == "C5":
            Fsnap = Floo[r0 - 1] if r0 >= 1 else np.zeros(RANK)
            x = np.concatenate([own, Fsnap])
        else:
            x = np.concatenate([own, Glag[r0]])
        for h in range(horizon):
            eta = fit["a"][h] + float(fit["W"][h] @ x) + logdt
            mu = np.exp(np.clip(eta, -30.0, 30.0))
            out[oi, h] = float(poisson_nll_capped(
                np.asarray(mu), np.asarray(capped[h]), int(n_grid)))
    return out


# ---------------------------------------------------------------------------
# causality gate: zero out all counts from origin onward; NLL must not move
# ---------------------------------------------------------------------------

def causality_gate(hist_full, basis, arm, j, fit, origins_sample, lags, dt,
                   horizon, n_grid):
    maxdiff = 0.0
    for r0 in origins_sample:
        r0 = int(r0)
        base = score_arm(hist_full, basis, arm, j, fit, [r0], lags, dt,
                         horizon, n_grid)
        pert = hist_full.copy()
        pert[r0:, :] = 0  # erase everything at/after the origin
        pb = score_arm(pert, basis, arm, j, fit, [r0], lags, dt, horizon,
                       n_grid)
        # observed counts differ (zeroed) so NLL values legitimately change
        # through the OBSERVATION argument, not through features; test the
        # prediction eta instead: recompute mu in both panels directly.
        maxdiff = max(maxdiff, float(np.abs(base - pb).max()))
    return maxdiff


def causality_gate_eta(hist_full, basis, arm, j, fit, origins_sample, lags,
                       dt):
    """Causal gate on the linear predictor: predictions mu(h) at each origin
    must be bitwise invariant when all counts at/after the origin are erased.
    Returns max abs diff of mu across sampled origins."""
    def mus(panel):
        Xown = mach.build_history_features(panel, lags)
        Ffull = factor_series(panel, basis)
        xj = np.log1p(panel[:, j].astype(np.float64)) - basis["mu"][j]
        Floo = loo_remove(Ffull, xj, basis["B"][j])
        Glag = cross_lag_series_loo(panel, basis, lags, j)
        res = []
        for r0 in origins_sample:
            r0 = int(r0)
            own = Xown[r0, j, :]
            if arm == "C5":
                Fsnap = Floo[r0 - 1] if r0 >= 1 else np.zeros(RANK)
                x = np.concatenate([own, Fsnap])
            else:
                x = np.concatenate([own, Glag[r0]])
            res.append([float(fit["a"][h] + fit["W"][h] @ x)
                        for h in range(HORIZON)])
        return np.asarray(res)
    m1 = mus(hist_full)
    pert = hist_full.copy()
    for r0 in origins_sample:
        pert[int(r0):, :] = 0
    # note: erasing at the FIRST sampled origin affects later origins' history
    # legitimately; test per-origin in isolation instead
    worst = 0.0
    for r0 in origins_sample:
        p2panel = hist_full.copy()
        p2panel[int(r0):, :] = 0
        m_a = mus(hist_full)
        m_b = mus(p2panel)
        oi = list(origins_sample).index(r0)
        worst = max(worst, float(np.abs(m_a[oi] - m_b[oi]).max()))
    return worst


# ---------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------

def _heldout_indices(n_units):
    hrng = np.random.default_rng(4242)
    return [int(x) for x in hrng.permutation(n_units).tolist()[:12]]


def run_real_cell(animal: str) -> dict:
    verify_protocol()
    out_path = contract.ROOT / CELL_DIR / f"{animal}_cross_history_cell.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") == PROTOCOL_SHA256 and old.get("animal") == animal:
            print(f"[real] skip existing {out_path}", flush=True)
            return old
    t_all = time.time()
    assets = p2.load_real_assets(animal, "bin250")
    fit_counts = assets["fit_counts"] if "fit_counts" in assets else None
    # p2.load_real_assets returns dict; inspect keys
    if fit_counts is None:
        fit_counts = assets["counts_fit"] if "counts_fit" in assets else None
    _require(fit_counts is not None, f"fit counts missing in assets for {animal}")

    eval_counts = assets.get("eval_counts")
    if eval_counts is None:
        eval_counts = assets.get("counts_eval")
    _require(eval_counts is not None, "eval counts missing")
    hist_full = np.vstack([fit_counts, eval_counts]).astype(np.int64)
    Tfit = fit_counts.shape[0]

    p2cell_path = contract.ROOT / p2.REAL_DIR / f"{animal}_bin250_cell.json"
    _require(p2cell_path.exists(), f"missing P2 real cell {p2cell_path}")
    p2cell = json.loads(p2cell_path.read_text())
    heldout = [int(x) for x in p2cell["heldout_indices"]]
    origins = [int(x) for x in p2cell["origins_r0_abs"]]

    basis = fit_pca_basis(fit_counts)

    arms_out = {}
    nll = {}
    for arm in ("C5", "C6"):
        t0 = time.time()
        arr = np.zeros((len(origins), HORIZON, len(heldout)))
        fits_meta = []
        for ui, j in enumerate(heldout):
            fit = fit_arm(fit_counts, basis, arm, j, HORIZON, LAGS, DT)
            arr[:, :, ui] = score_arm(hist_full, basis, arm, j, fit, origins,
                                      LAGS, DT, HORIZON, N_GRID)
            fits_meta.append({
                "unit": int(j), "lambda_per_h": [float(x) for x in fit["lambda"]],
                "converged": bool(np.all(fit["converged"])),
            })
        nll[arm] = arr
        arms_out[arm] = {"seconds": round(time.time() - t0, 2), "fits": fits_meta}

    # risks at 1s endpoint (first 4 bins at 250ms)
    h1s = 4
    risk1 = {arm: nll[arm][:, :h1s, :].mean(axis=(0, 1)) for arm in nll}

    # reference arms from archived P2 cell (bitwise reuse)
    ref = {}
    for armref in ("C0", "C1", "C2", "C3", "C4"):
        ref[armref] = np.array(
            p2cell["arms"][armref]["risk_1s_per_heldout_unit"], dtype=np.float64)

    # gates
    gates = {}
    gates["G-DATA"] = {"pass": True, "detail": "p2.load_real_assets SHA-verified internally"}
    finite = bool(all(np.isfinite(a).all() for a in nll.values()))
    gates["G-FIN"] = {"pass": finite}
    # crosscheck: reference risks bitwise equal to archived arrays in npz
    npz_path = contract.ROOT / p2.REAL_DIR / f"{animal}_bin250_scores.npz"
    z = np.load(npz_path)
    cc = True
    cc_detail = {}
    for armref in ("C0", "C1", "C2", "C3", "C4"):
        key = f"risk1_{armref}"
        same = bool(np.array_equal(z[key], ref[armref]))
        cc_detail[armref] = {"bitwise_equal": same,
                             "max_abs_diff": float(np.abs(z[key] - ref[armref]).max())}
        cc = cc and same
    gates["G-CROSSCHECK"] = {"pass": cc, "detail": cc_detail}
    # causality on eta, sample 4 origins, first heldout unit
    sample = [origins[0], origins[16], origins[32], origins[47]]
    cg = 0.0
    for arm in ("C5", "C6"):
        j = heldout[0]
        fit = fit_arm(fit_counts, basis, arm, j, HORIZON, LAGS, DT)
        cg = max(cg, causality_gate_eta(hist_full, basis, arm, j, fit, sample,
                                        LAGS, DT))
    gates["G-CAUSAL"] = {"pass": bool(cg == 0.0), "max_abs_diff_eta": float(cg),
                         "sampled_origins": [int(x) for x in sample]}

    diff53 = risk1["C5"] - ref["C3"]
    diff63 = risk1["C6"] - ref["C3"]
    diff65 = risk1["C6"] - risk1["C5"]
    readout = {
        "definition": "risk diffs in nats/bin at 1s endpoint; positive diff(Cx-C3) means C3 (dynamic latent) better",
        "risk1_C5_per_unit": [float(x) for x in risk1["C5"]],
        "risk1_C6_per_unit": [float(x) for x in risk1["C6"]],
        "risk1_C3_ref_per_unit": [float(x) for x in ref["C3"]],
        "C5_minus_C3_mean": float(diff53.mean()),
        "C5_minus_C3_median": float(np.median(diff53)),
        "C6_minus_C3_mean": float(diff63.mean()),
        "C6_minus_C3_median": float(np.median(diff63)),
        "C6_minus_C5_mean": float(diff65.mean()),
        "C6_minus_C5_median": float(np.median(diff65)),
    }
    out = {
        "schema": "magi_hg.wave1.cross_history.real_cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "animal": animal,
        "geometry": {"bin_ms": 250, "dt": DT, "lags": LAGS,
                     "horizon_bins": HORIZON, "n_origins": len(origins),
                     "rank": RANK, "ridge_grid": list(RIDGE_GRID)},
        "pca": {"explained_variance": [float(x) for x in basis["explained_variance"]],
                "total_variance": float(basis["total_variance"])},
        "heldout_indices": heldout,
        "origins_r0_abs": origins,
        "arms": arms_out,
        "readout": readout,
        "finite_all": finite,
        "gates": gates,
        "seconds": round(time.time() - t_all, 2),
    }
    npz_out = contract.ROOT / CELL_DIR / f"{animal}_cross_history_scores.npz"
    np.savez(npz_out, nll_C5=nll["C5"], nll_C6=nll["C6"],
             heldout_indices=np.asarray(heldout),
             origins_r0_abs=np.asarray(origins))
    out["cell_npz_path"] = str(npz_out.relative_to(contract.ROOT))
    out["cell_npz_sha256"] = _sha_file(npz_out)
    _write_json(out_path, out)
    print(f"[real] {animal} C5-C3={readout['C5_minus_C3_mean']:+.4e} "
          f"C6-C3={readout['C6_minus_C3_mean']:+.4e} in {out['seconds']}s", flush=True)
    return out


def run_sim_cell(truth: str, seed: int) -> dict:
    verify_protocol()
    _require(truth in SIM_TRUTHS, f"bad truth {truth}")
    _require(int(seed) in SIM_SEEDS, f"seed {seed} not in frozen seeds")
    out_path = contract.ROOT / CELL_DIR / f"sim_{truth}_s{seed}_cross_history_cell.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") == PROTOCOL_SHA256:
            print(f"[sim] skip existing {out_path}", flush=True)
            return old
    t_all = time.time()
    gen_meta, Y = p2._sim_generate(truth, int(seed))
    sha = p2._sha_bytes(Y.tobytes())
    # verify bitwise identity with archived P2 panel
    arch = json.loads((contract.ROOT / p2.SIM_DIR / f"sim_{truth}_s{seed}.json").read_text())
    sha_match = bool(arch["panel_sha256"] == sha)
    T_FIT = p2.SIM_GEOMETRY["t_fit_bins"]
    Yfit, Yev = Y[:T_FIT], Y[T_FIT:]
    hist_full = np.vstack([Yfit, Yev]).astype(np.int64)
    heldout = [int(x) for x in arch["heldout_indices"]]
    origins = [int(x) for x in arch["origins_r0"]]

    basis = fit_pca_basis(Yfit)
    nll = {}
    for arm in ("C5", "C6"):
        arr = np.zeros((len(origins), HORIZON, len(heldout)))
        for ui, j in enumerate(heldout):
            fit = fit_arm(Yfit, basis, arm, j, HORIZON, LAGS, DT)
            arr[:, :, ui] = score_arm(hist_full, basis, arm, j, fit, origins,
                                      LAGS, DT, HORIZON, N_GRID)
        nll[arm] = arr
    h1s = 4
    risk1 = {arm: nll[arm][:, :h1s, :].mean(axis=(0, 1)) for arm in nll}
    ref_c3 = np.array(arch["arms"]["C3"]["risk_1s_per_heldout_unit"], dtype=np.float64)
    diff53 = risk1["C5"] - ref_c3
    diff63 = risk1["C6"] - ref_c3
    finite = bool(all(np.isfinite(a).all() for a in nll.values()))
    out = {
        "schema": "magi_hg.wave1.cross_history.sim_cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "truth": truth, "seed": int(seed),
        "generator": gen_meta,
        "panel_sha256": sha,
        "panel_sha_match_archived_p2": sha_match,
        "heldout_indices": heldout,
        "origins_r0": origins,
        "readout": {
            "C5_minus_C3_mean": float(diff53.mean()),
            "C5_minus_C3_median": float(np.median(diff53)),
            "C6_minus_C3_mean": float(diff63.mean()),
            "C6_minus_C3_median": float(np.median(diff63)),
            "risk1_C5_per_unit": [float(x) for x in risk1["C5"]],
            "risk1_C6_per_unit": [float(x) for x in risk1["C6"]],
            "risk1_C3_ref_per_unit": [float(x) for x in ref_c3],
        },
        "finite_all": finite,
        "seconds": round(time.time() - t_all, 2),
    }
    _write_json(out_path, out)
    print(f"[sim] {truth} s{seed} C5-C3={out['readout']['C5_minus_C3_mean']:+.4e} "
          f"C6-C3={out['readout']['C6_minus_C3_mean']:+.4e} sha_match={sha_match}", flush=True)
    return out


def aggregate() -> dict:
    verify_protocol()
    per_animal = {}
    for animal in ANIMALS:
        p = contract.ROOT / CELL_DIR / f"{animal}_cross_history_cell.json"
        _require(p.exists(), f"missing real cell {animal}")
        d = json.loads(p.read_text())
        _require(d["protocol_sha256"] == PROTOCOL_SHA256, "cell sha mismatch")
        per_animal[animal] = {
            "C5_minus_C3_mean": d["readout"]["C5_minus_C3_mean"],
            "C5_minus_C3_median": d["readout"]["C5_minus_C3_median"],
            "C6_minus_C3_mean": d["readout"]["C6_minus_C3_mean"],
            "C6_minus_C3_median": d["readout"]["C6_minus_C3_median"],
            "C6_minus_C5_mean": d["readout"]["C6_minus_C5_mean"],
            "gates_pass": {g: d["gates"][g].get("pass") for g in d["gates"]},
        }
    sim = {}
    for truth in SIM_TRUTHS:
        rows = []
        for seed in SIM_SEEDS:
            p = contract.ROOT / CELL_DIR / f"sim_{truth}_s{seed}_cross_history_cell.json"
            _require(p.exists(), f"missing sim cell {truth} {seed}")
            d = json.loads(p.read_text())
            rows.append({"seed": seed,
                         "C5_minus_C3_mean": d["readout"]["C5_minus_C3_mean"],
                         "C6_minus_C3_mean": d["readout"]["C6_minus_C3_mean"],
                         "panel_sha_match": d["panel_sha_match_archived_p2"]})
        sim[truth] = {
            "per_seed": rows,
            "C5_minus_C3_median_seeds": float(np.median([r["C5_minus_C3_mean"] for r in rows])),
            "C6_minus_C3_median_seeds": float(np.median([r["C6_minus_C3_mean"] for r in rows])),
        }
    v53 = np.array([per_animal[a]["C5_minus_C3_mean"] for a in sorted(per_animal)])
    v63 = np.array([per_animal[a]["C6_minus_C3_mean"] for a in sorted(per_animal)])
    cohort = {
        "C5_minus_C3": {"median": float(np.median(v53)), "mean": float(v53.mean()),
                        "n_positive": int((v53 > 0).sum()),
                        "per_animal": {a: float(x) for a, x in zip(sorted(per_animal), v53)}},
        "C6_minus_C3": {"median": float(np.median(v63)), "mean": float(v63.mean()),
                        "n_positive": int((v63 > 0).sum()),
                        "per_animal": {a: float(x) for a, x in zip(sorted(per_animal), v63)}},
    }

    def wilcoxon_greater(diffs):
        d = [x for x in diffs if abs(x) > 0]
        n = len(d)
        if n == 0:
            return 0.0, 1.0
        sa = sorted(abs(x) for x in d)
        def rankof(v):
            idxs = [i + 1 for i, a in enumerate(sa) if a == abs(v)]
            return sum(idxs) / len(idxs)
        r = [rankof(x) for x in d]
        W = sum(r[i] for i in range(n) if d[i] > 0)
        from itertools import product as iproduct
        cnt = ext = 0
        for signs in iproduct([0, 1], repeat=n):
            w = sum(r[i] for i in range(n) if signs[i])
            cnt += 1
            if w >= W - 1e-9:
                ext += 1
        return W, ext / cnt

    w53, p53 = wilcoxon_greater(list(v53))
    w63, p63 = wilcoxon_greater(list(v63))
    cohort["C5_minus_C3"]["wilcoxon_Wplus"] = float(w53)
    cohort["C5_minus_C3"]["wilcoxon_p_one_sided"] = float(p53)
    cohort["C6_minus_C3"]["wilcoxon_Wplus"] = float(w63)
    cohort["C6_minus_C3"]["wilcoxon_p_one_sided"] = float(p63)

    # pre-frozen interpretation branches
    dynamic_matters = bool(np.median(v53) >= CEILING)
    latent_not_crossdrive = bool(np.median(v63) >= CEILING)
    static_sufficient = bool(abs(np.median(v53)) < CEILING)
    crossdrive_sufficient = bool(abs(np.median(v63)) < CEILING)
    branches = {
        "dynamic_matters": dynamic_matters,
        "latent_not_crossdrive": latent_not_crossdrive,
        "static_sufficient": static_sufficient,
        "crossdrive_sufficient": crossdrive_sufficient,
    }
    if dynamic_matters and latent_not_crossdrive:
        classification = "dynamic_latent_confirmed"
    elif static_sufficient and crossdrive_sufficient:
        classification = "neither_dynamics_nor_latent_needed"
    elif crossdrive_sufficient and dynamic_matters:
        classification = "crossdrive_sufficient_but_dynamics_matter_inconsistent"
    else:
        classification = "mixed"
    out = {
        "schema": "magi_hg.wave1.cross_history.score.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "per_animal": per_animal,
        "sim_calibration": sim,
        "cohort": cohort,
        "branches": branches,
        "classification": classification,
        "ceiling": CEILING,
    }
    _write_json(contract.ROOT / SCORE_PATH, out)
    print(f"[aggregate] classification={classification} "
          f"C5-C3 med={cohort['C5_minus_C3']['median']:+.4e} "
          f"C6-C3 med={cohort['C6_minus_C3']['median']:+.4e}", flush=True)
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "real-cell":
        run_real_cell(sys.argv[2])
    elif cmd == "sim-cell":
        run_sim_cell(sys.argv[2], int(sys.argv[3]))
    elif cmd == "aggregate":
        aggregate()
    elif cmd == "check":
        verify_protocol()
        print("protocol sha ok")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
