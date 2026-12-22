"""MAGI-HG P2-Long-History runner (frozen protocol, deterministic new arms).

CLI:
  python -m experiments.magi_hg_round.p2_long_history check
  python -m experiments.magi_hg_round.p2_long_history animal-cell <animal>
  python -m experiments.magi_hg_round.p2_long_history aggregate
  python -m experiments.magi_hg_round.p2_long_history validate

Read-only imports of frozen machinery.  New arms are deterministic exact or
ridge Poisson NLL; references C0..C6 are read from archived P2/Wave1 cells.
No .npz files are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import gammainc, gammaln
from scipy.stats import rankdata, wilcoxon

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_1a_machinery_v3 as mach
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import wave1_cross_history as wave1

PROTOCOL_PATH = "results/magi_hg/p2_long_history_protocol.json"
PROTOCOL_SHA256 = "dd3830ece9d9867442d09882de49d731951dec0db94458bd0f9f9fefe935e62f"
CELL_DIR = "results/magi_hg/p2_long_history_cells"
SCORE_PATH = "results/magi_hg/p2_long_history_score.json"
VALIDATION_PATH = "results/magi_hg/p2_long_history_validation.json"
SCHEMA = "magi_hg.p2_long_history.protocol.v1"
CELL_SCHEMA = "magi_hg.p2_long_history.cell.v1"
SCORE_SCHEMA = "magi_hg.p2_long_history.score.v1"
VALIDATION_SCHEMA = "magi_hg.p2_long_history.validation.v1"

ANIMALS = ("CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048")
ARMS = ("L1_EWMA_long", "L2_H4L16", "L3_H4L32", "L4_MSGLM",
        "R1_RLF_AR1", "R2_RLF_AR4")
REF_ARMS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6")
REF_P2_ARMS = ("C0", "C1", "C2", "C3", "C4")

DT = 0.25
LAGS = 4
HORIZON = 8
H1S = 4
H2S = 8
N_GRID = 200
HELDOUT_N = 12
N_ORIGINS = 48
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
EWMA_LONG_HL_MS = (100.0, 250.0, 500.0, 1000.0, 2000.0,
                   4000.0, 8000.0, 16000.0, 32000.0)
LEGACY_HL_MS = (100.0, 250.0, 500.0, 1000.0, 2000.0)
MS_HL_S = (0.5, 2.0, 8.0, 32.0)
RANK = 4
VAR_RIDGE = 1e-6
RIDGE_GRID = (1.0, 10.0, 100.0)
GLM_RIDGE = 1.0
CEILING = 2e-4
CAUSAL_ORIGIN_IDX = (0, 24, 47)
REPRO_TOL = 1e-12


def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def _cell_path(animal: str) -> Path:
    return contract.ROOT / CELL_DIR / f"{animal}_long_history_cell.json"


# ---------------------------------------------------------------------------
# protocol / artifact validation
# ---------------------------------------------------------------------------

def load_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.exists(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode())
    geom = proto.get("geometry", {})
    checks = {
        "sha_matches_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": bool(proto.get("schema") == SCHEMA),
        "animals_ok": bool(tuple(proto.get("animals", [])) == ANIMALS),
        "arms_ok": bool(tuple(proto.get("arm_order", [])) == ARMS),
        "geometry_ok": bool(
            float(geom.get("dt", -1)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("total_bins", -1)) == TOTAL_BINS
            and int(geom.get("lags", -1)) == LAGS
            and int(geom.get("horizon_bins", -1)) == HORIZON
            and int(geom.get("h1s_bins", -1)) == H1S
            and int(geom.get("h2s_bins", -1)) == H2S
            and int(geom.get("heldout_n", -1)) == HELDOUT_N
            and int(geom.get("n_origins", -1)) == N_ORIGINS
            and int(geom.get("n_grid", -1)) == N_GRID
        ),
        "grids_ok": bool(
            tuple(proto["arms"]["L1_EWMA_long"]["half_life_grid_ms"]) == EWMA_LONG_HL_MS
            and tuple(proto["arms"]["L1_EWMA_long"]["legacy_grid_ms"]) == LEGACY_HL_MS
            and tuple(proto["arms"]["L4_MSGLM"]["ewma_halflives_s"]) == MS_HL_S
            and tuple(proto["arms"]["R1_RLF_AR1"]["decoder_ridge_grid"]) == RIDGE_GRID
            and int(proto["arms"]["L2_H4L16"]["lags"]) == 16
            and int(proto["arms"]["L3_H4L32"]["lags"]) == 32
            and int(proto["arms"]["R1_RLF_AR1"]["var_lags"]) == 1
            and int(proto["arms"]["R2_RLF_AR4"]["var_lags"]) == 4
            and float(proto["arms"]["R1_RLF_AR1"]["var_ridge"]) == VAR_RIDGE
        ),
        "scored_false": bool(proto.get("scored") is False),
        "promotion_none": bool(proto.get("promotion") == "none"),
        "execution_revisions_empty": bool(proto.get("execution_revisions") == []),
    }
    info = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    _require(info["pass"], f"G-PROTO failed: {checks}")
    return proto, info


def verify_reference_artifacts(proto: dict) -> dict:
    refs = proto.get("reference_artifacts", {})
    mismatches = []
    checked = {}
    for rel, expected in sorted(refs.items()):
        path = contract.ROOT / rel
        if not path.exists():
            mismatches.append({"path": rel, "error": "missing"})
            continue
        actual = _sha_file(path)
        checked[rel] = actual
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual})
    return {"n_checked": len(checked), "mismatches": mismatches,
            "checked_sha256": checked, "pass": len(mismatches) == 0}


def load_reference_cells(animal: str, proto: dict, assets: dict) -> dict:
    p2_rel = f"results/magi_hg/p2_cosmoothing_real_cells/{animal}_bin250_cell.json"
    w1_rel = f"results/magi_hg/wave1_cross_history_cells/{animal}_cross_history_cell.json"
    refs = proto["reference_artifacts"]
    p2_path = contract.ROOT / p2_rel
    w1_path = contract.ROOT / w1_rel
    _require(p2_path.exists() and w1_path.exists(),
             f"missing reference cells for {animal}")
    p2_sha = _sha_file(p2_path)
    w1_sha = _sha_file(w1_path)
    _require(p2_sha == refs[p2_rel], f"p2 reference cell SHA mismatch {animal}")
    _require(w1_sha == refs[w1_rel], f"wave1 reference cell SHA mismatch {animal}")
    p2_cell = json.loads(p2_path.read_text())
    w1_cell = json.loads(w1_path.read_text())

    p2_proto_sha = refs["results/magi_hg/p2_cosmoothing_protocol.json"]
    w1_proto_sha = refs["results/magi_hg/wave1_protocol.json"]
    _require(p2_cell.get("protocol_sha256") == p2_proto_sha,
             f"p2 cell embedded protocol SHA mismatch {animal}")
    _require(w1_cell.get("protocol_sha256") == w1_proto_sha,
             f"wave1 cell embedded protocol SHA mismatch {animal}")
    _require(p2_cell.get("animal") == animal and p2_cell.get("resolution") == "bin250",
             f"p2 cell animal/resolution mismatch {animal}")
    _require(w1_cell.get("animal") == animal, f"wave1 cell animal mismatch {animal}")

    n_units = int(assets["fit_counts"].shape[1])
    expected_heldout = p2.heldout_indices(n_units)
    heldout_p2 = [int(x) for x in p2_cell["heldout_indices"]]
    heldout_w1 = [int(x) for x in w1_cell["heldout_indices"]]
    heldout_assets = [int(x) for x in assets["heldout"]]
    origins_p2 = [int(x) for x in p2_cell["origins_r0_abs"]]
    origins_w1 = [int(x) for x in w1_cell["origins_r0_abs"]]
    heldout_ok = bool(
        heldout_p2 == heldout_w1 == heldout_assets == expected_heldout
        and len(expected_heldout) == HELDOUT_N
    )
    origins_expected = list(range(480, 480 + 4 * N_ORIGINS, 4))
    origins_ok = bool(
        origins_p2 == origins_w1 == origins_expected
        and len(origins_expected) == N_ORIGINS
    )
    geom_ok = bool(
        float(p2_cell["geometry"].get("dt", -1)) == DT
        and int(p2_cell["geometry"].get("fit_bins", -1)) == FIT_BINS
        and int(p2_cell["geometry"].get("lags", -1)) == LAGS
        and int(p2_cell["geometry"].get("horizon_bins", -1)) == HORIZON
    )
    _require(heldout_ok, f"heldout mismatch {animal}")
    _require(origins_ok, f"origins mismatch {animal}")
    _require(geom_ok, f"geometry mismatch {animal}")

    risk1 = {}
    risk2 = {}
    for arm in REF_P2_ARMS:
        risk1[arm] = np.asarray(p2_cell["arms"][arm]["risk_1s_per_heldout_unit"],
                                dtype=np.float64)
        risk2[arm] = np.asarray(p2_cell["arms"][arm]["risk_2s_per_heldout_unit"],
                                dtype=np.float64)
    readout = w1_cell["readout"]
    risk1["C3_wave1_ref"] = np.asarray(readout["risk1_C3_ref_per_unit"],
                                       dtype=np.float64)
    risk1["C5"] = np.asarray(readout["risk1_C5_per_unit"], dtype=np.float64)
    risk1["C6"] = np.asarray(readout["risk1_C6_per_unit"], dtype=np.float64)

    shapes_ok = all(a.shape == (HELDOUT_N,) for a in risk1.values()) and all(
        a.shape == (HELDOUT_N,) for a in risk2.values())
    finite_ok = all(np.isfinite(a).all() for a in risk1.values()) and all(
        np.isfinite(a).all() for a in risk2.values())
    c3_diff = float(np.max(np.abs(risk1["C3"] - risk1["C3_wave1_ref"])))
    c3_bitwise = bool(risk1["C3"].tobytes() == risk1["C3_wave1_ref"].tobytes())
    ref_gate = {
        "arms_checked": list(REF_ARMS),
        "shapes_ok": bool(shapes_ok),
        "finite_ok": bool(finite_ok),
        "C3_p2_vs_wave1_max_abs_diff": c3_diff,
        "C3_p2_vs_wave1_bitwise_equal": c3_bitwise,
        "pass": bool(shapes_ok and finite_ok and c3_diff == 0.0),
    }
    return {
        "animal": animal,
        "heldout": heldout_p2,
        "origins": origins_p2,
        "risk1": risk1,
        "risk2": risk2,
        "p2_cell_sha256": p2_sha,
        "wave1_cell_sha256": w1_sha,
        "p2_protocol_sha256": p2_proto_sha,
        "wave1_protocol_sha256": w1_proto_sha,
        "g_data": {
            "p2_cell_rel": p2_rel,
            "p2_cell_sha256": p2_sha,
            "wave1_cell_rel": w1_rel,
            "wave1_cell_sha256": w1_sha,
            "p2_protocol_sha256": p2_proto_sha,
            "wave1_protocol_sha256": w1_proto_sha,
            "heldout_ok": heldout_ok,
            "origins_ok": origins_ok,
            "geometry_ok": geom_ok,
            "p2_load_real_assets_internal_sha": True,
            "pass": True,
        },
        "g_ref": ref_gate,
    }


# ---------------------------------------------------------------------------
# EWMA long selection / scoring
# ---------------------------------------------------------------------------

def select_ewma_halflife(fit_counts, dt: float, grid_ms) -> dict:
    """Vectorized mirror of frozen mach.ewma_select_halflife over grid_ms."""
    Y = np.asarray(fit_counts, dtype=np.float64)
    T, n = Y.shape
    mubar = Y.mean(axis=0)
    gamma = gammaln(Y + 1.0)
    best_ll = np.full(n, -np.inf)
    best_alpha = np.zeros(n)
    best_hl = np.zeros(n)
    for hl_ms in grid_ms:
        hl_bins = (float(hl_ms) / 1000.0) / dt
        alpha = 1.0 - 0.5 ** (1.0 / hl_bins)
        ll = np.zeros(n)
        s = mubar.copy()
        for t in range(1, T):
            s = alpha * Y[t - 1] + (1.0 - alpha) * s
            pred = mubar + (s - mubar) * (1.0 - alpha)
            mu = np.maximum(pred, 1e-12)
            ll += Y[t] * np.log(mu) - mu - gamma[t]
        better = ll > best_ll
        best_ll = np.where(better, ll, best_ll)
        best_alpha = np.where(better, alpha, best_alpha)
        best_hl = np.where(better, float(hl_ms) / 1000.0, best_hl)
    return {"halflife_s": best_hl, "alpha": best_alpha,
            "mubar": mubar, "fit_ll": best_ll}


def score_ewma_panel(panel, alpha, mubar, heldout, origins, dt, n_grid):
    panel = np.asarray(panel, dtype=np.int64)
    Sall = mach.ewma_states(panel, alpha, mubar)
    O, H, m = len(origins), HORIZON, len(heldout)
    out = np.empty((O, H, m), dtype=np.float64)
    ho = np.asarray(heldout, dtype=np.int64)
    for oi, r0 in enumerate(origins):
        r0 = int(r0)
        obs = panel[r0:r0 + H][:, ho]
        out[oi] = p2._ewma_predict_nll_safe(
            Sall[r0 - 1][ho], alpha[ho], mubar[ho], obs, dt, n_grid)
    return out


# ---------------------------------------------------------------------------
# linear multistep arms (L2/L3/L4 and C2 repro)
# ---------------------------------------------------------------------------

def fit_linear_multistep(Yfit, Xfit, heldout, horizon, dt,
                         ridge=GLM_RIDGE, h4_order=False):
    Yfit = np.asarray(Yfit, dtype=np.float64)
    T = Yfit.shape[0]
    logdt = np.log(dt)
    fits = []
    for j in heldout:
        j = int(j)
        p = Xfit.shape[2]
        a = np.zeros(horizon, dtype=np.float64)
        W = np.zeros((horizon, p), dtype=np.float64)
        conv = np.zeros(horizon, dtype=bool)
        for h in range(horizon):
            rows = np.arange(0, T - h)
            tgt = Yfit[rows + h, j].astype(np.float64)
            Xr = Xfit[rows, j, :]
            ai, wi, ci = mach.fit_poisson_ridge(
                Xr, tgt, ridge, fit_intercept=True,
                offset=np.full(len(rows), logdt))
            a[h], W[h], conv[h] = ai, wi, ci
        fits.append({"a": a, "W": W, "converged": conv})
    return fits


def score_linear_arm(target_panel, feature_X, heldout, origins, fits,
                     dt, n_grid, horizon=HORIZON):
    target_panel = np.asarray(target_panel, dtype=np.float64)
    O, m = len(origins), len(heldout)
    out = np.empty((O, horizon, m), dtype=np.float64)
    for ui, j in enumerate(heldout):
        j = int(j)
        a = fits[ui]["a"]
        W = fits[ui]["W"]
        for oi, r0 in enumerate(origins):
            r0 = int(r0)
            obs = target_panel[r0:r0 + horizon, j].astype(np.float64)
            x = feature_X[r0, j, :]
            out[oi, :, ui] = mach.direct_multistep_nll(
                a[:, None], W[:, None, :], x[None, :], obs[:, None],
                dt, n_grid)[:, 0]
    return out


def build_ms_features(panel, mubar, ms_halflives_s, lags, dt):
    """8-dim features: own lags + log EWMA anomaly at fixed half-lives."""
    panel = np.asarray(panel, dtype=np.int64)
    T, n = panel.shape
    own = mach.build_history_features(panel, lags)
    anoms = np.empty((T, n, len(ms_halflives_s)), dtype=np.float64)
    for bi, hl_s in enumerate(ms_halflives_s):
        hl_bins = float(hl_s) / dt
        alpha = 1.0 - 0.5 ** (1.0 / hl_bins)
        S = mach.ewma_states(panel, np.full(n, alpha, dtype=np.float64),
                             np.asarray(mubar, dtype=np.float64))
        Prev = np.empty((T, n), dtype=np.float64)
        Prev[0] = mubar
        Prev[1:] = S[:-1]
        anoms[:, :, bi] = np.log((Prev + 0.5) / (mubar[None, :] + 0.5))
    return np.concatenate([own, anoms], axis=2)


# ---------------------------------------------------------------------------
# recursive low-rank factor arms (R1/R2)
# ---------------------------------------------------------------------------

def _fit_ridge_cv(Xrows, tgt, logdt):
    R = Xrows.shape[0]
    half = R // 2
    X1, y1 = Xrows[:half], tgt[:half]
    X2, y2 = Xrows[half:], tgt[half:]
    off1 = np.full(X1.shape[0], logdt)
    off2 = np.full(X2.shape[0], logdt)
    best = None
    for lam in RIDGE_GRID:
        a, w, _conv = mach.fit_poisson_ridge(
            X1, y1, lam, fit_intercept=True, offset=off1)
        eta = a + X2 @ w + off2
        eta_c = np.clip(eta, -30.0, 30.0)
        nll = float((np.exp(eta_c) - y2 * eta_c).mean())
        if best is None or nll < best["nll"]:
            best = {"lam": lam, "nll": nll}
    lam = best["lam"]
    a, w, conv = mach.fit_poisson_ridge(
        Xrows, tgt, lam, fit_intercept=True,
        offset=np.full(R, logdt))
    return {"intercept": float(a), "coef": np.asarray(w, dtype=np.float64),
            "lambda": float(lam), "converged": bool(conv)}


def fit_var(F, p_lag, ridge):
    F = np.asarray(F, dtype=np.float64)
    T, R = F.shape
    rows = np.arange(p_lag, T)
    cols = [np.ones(len(rows), dtype=np.float64)]
    for lag in range(1, p_lag + 1):
        cols.append(F[rows - lag])
    X = np.column_stack(cols)
    Y = F[rows]
    pen = np.ones(X.shape[1], dtype=np.float64) * ridge
    pen[0] = 0.0
    A = X.T @ X + np.diag(pen)
    beta = np.linalg.solve(A, X.T @ Y)
    c = beta[0].copy()
    Bs = [beta[1 + lag * R:1 + (lag + 1) * R, :].copy()
          for lag in range(p_lag)]
    resid = Y - X @ beta
    return {"c": c, "B": Bs, "p_lag": p_lag, "ridge": ridge,
            "n_rows": int(len(rows)),
            "resid_ss": float(np.sum(resid * resid)),
            "finite": bool(np.isfinite(beta).all())}


def histories_at(F, ts, p_lag):
    ts = np.asarray(ts, dtype=np.int64)
    R = F.shape[1]
    _ = R
    return np.stack([F[ts - lag] for lag in range(1, p_lag + 1)], axis=1)


def forecast_var_steps(var, hist, steps):
    cur = np.array(hist, dtype=np.float64, copy=True)  # (N,p,R)
    N, p_lag, R = cur.shape
    out = np.empty((steps, N, R), dtype=np.float64)
    for s in range(steps):
        pred = var["c"][None, :].copy()
        for lag in range(p_lag):
            pred = pred + cur[:, lag, :] @ var["B"][lag]
        if p_lag > 1:
            cur = np.concatenate([pred[:, None, :], cur[:, :-1, :]], axis=1)
        else:
            cur = pred[:, None, :]
        out[s] = pred
    return out


def fit_rlf_arm(Yfit, heldout, basis, p_lag, horizon=HORIZON,
                own_lags=LAGS, dt=DT):
    Yfit = np.asarray(Yfit, dtype=np.float64)
    T = Yfit.shape[0]
    Xown = mach.build_history_features(Yfit, own_lags)
    Ffit = wave1.factor_series(Yfit, basis)
    logdt = np.log(dt)
    fits = []
    for j in heldout:
        j = int(j)
        xj = np.log1p(Yfit[:, j].astype(np.float64)) - basis["mu"][j]
        Floo = wave1.loo_remove(Ffit, xj, basis["B"][j])
        var = fit_var(Floo, p_lag, VAR_RIDGE)
        ts_all = np.arange(p_lag, T)
        hist_all = histories_at(Floo, ts_all, p_lag)
        preds = forecast_var_steps(var, hist_all, horizon)
        p = own_lags + RANK
        a = np.zeros(horizon, dtype=np.float64)
        W = np.zeros((horizon, p), dtype=np.float64)
        conv = np.zeros(horizon, dtype=bool)
        lam_used = np.zeros(horizon, dtype=np.float64)
        for h in range(horizon):
            n_valid = T - h - p_lag
            Fhat = preds[h, :n_valid, :]
            Xr = np.concatenate([Xown[p_lag:T - h, j, :], Fhat], axis=1)
            tgt = Yfit[p_lag + h:T, j].astype(np.float64)
            fit = _fit_ridge_cv(Xr, tgt, logdt)
            a[h] = fit["intercept"]
            W[h] = fit["coef"]
            conv[h] = fit["converged"]
            lam_used[h] = fit["lambda"]
        fits.append({"a": a, "W": W, "converged": conv,
                     "lambda": lam_used, "var": var})
    return {"fits": fits, "p_lag": p_lag, "own_lags": own_lags}


def score_rlf_arm(target_panel, feature_panel, basis, heldout, origins, fits,
                  p_lag, horizon=HORIZON, own_lags=LAGS, dt=DT):
    target_panel = np.asarray(target_panel, dtype=np.float64)
    feature_panel = np.asarray(feature_panel, dtype=np.int64)
    Ttot = feature_panel.shape[0]
    _ = Ttot
    Xown = mach.build_history_features(feature_panel, own_lags)
    Ffull = wave1.factor_series(feature_panel, basis)
    logdt = np.log(dt)
    origins_arr = np.asarray(origins, dtype=np.int64)
    O, m = len(origins), len(heldout)
    out = np.empty((O, horizon, m), dtype=np.float64)
    for ui, j in enumerate(heldout):
        j = int(j)
        xj = np.log1p(feature_panel[:, j].astype(np.float64)) - basis["mu"][j]
        Floo = wave1.loo_remove(Ffull, xj, basis["B"][j])
        var = fits[ui]["var"]
        a = fits[ui]["a"]
        W = fits[ui]["W"]
        for oi, r0 in enumerate(origins):
            r0 = int(r0)
            hist_o = histories_at(Floo, np.array([r0], dtype=np.int64), p_lag)
            Fsteps = forecast_var_steps(var, hist_o, horizon)  # (H,1,R)
            obs = target_panel[r0:r0 + horizon, j].astype(np.float64)
            capped = np.minimum(obs, N_GRID)
            own = Xown[r0, j, :]
            for h in range(horizon):
                x = np.concatenate([own, Fsteps[h, 0]])
                eta = a[h] + float(W[h] @ x) + logdt
                mu = np.exp(np.clip(eta, -30.0, 30.0))
                out[oi, h, ui] = float(wave1.poisson_nll_capped(
                    np.asarray(mu), np.asarray(capped[h]), N_GRID))
    return out


# ---------------------------------------------------------------------------
# causal gate helpers
# ---------------------------------------------------------------------------

def _perturb_panel(panel, r0):
    pert = np.array(panel, dtype=np.int64, copy=True)
    pert[r0:] = (panel[r0:].astype(np.int64) * 5 + 13) % 997
    return pert


def _linear_origin_nll(target_panel, X_feat, heldout, r0, fits, dt):
    H, m = HORIZON, len(heldout)
    out = np.empty((H, m), dtype=np.float64)
    for ui, j in enumerate(heldout):
        j = int(j)
        obs = target_panel[r0:r0 + H, j].astype(np.float64)
        x = X_feat[r0, j, :]
        out[:, ui] = mach.direct_multistep_nll(
            fits[ui]["a"][:, None], fits[ui]["W"][:, None, :],
            x[None, :], obs[:, None], dt, N_GRID)[:, 0]
    return out


def _rlf_origin_nll(target_panel, feature_panel, basis, heldout, r0, fits,
                    p_lag, own_lags=LAGS, dt=DT):
    feature_panel = np.asarray(feature_panel, dtype=np.int64)
    target_panel = np.asarray(target_panel, dtype=np.float64)
    H, m = HORIZON, len(heldout)
    out = np.empty((H, m), dtype=np.float64)
    Xown = mach.build_history_features(feature_panel, own_lags)
    Ffull = wave1.factor_series(feature_panel, basis)
    logdt = np.log(dt)
    for ui, j in enumerate(heldout):
        j = int(j)
        xj = np.log1p(feature_panel[:, j].astype(np.float64)) - basis["mu"][j]
        Floo = wave1.loo_remove(Ffull, xj, basis["B"][j])
        hist_o = histories_at(Floo, np.array([r0], dtype=np.int64), p_lag)
        Fsteps = forecast_var_steps(fits[ui]["var"], hist_o, H)
        obs = target_panel[r0:r0 + H, j].astype(np.float64)
        capped = np.minimum(obs, N_GRID)
        own = Xown[r0, j, :]
        for h in range(H):
            x = np.concatenate([own, Fsteps[h, 0]])
            eta = fits[ui]["a"][h] + float(fits[ui]["W"][h] @ x) + logdt
            mu = np.exp(np.clip(eta, -30.0, 30.0))
            out[h, ui] = float(wave1.poisson_nll_capped(
                np.asarray(mu), np.asarray(capped[h]), N_GRID))
    return out


# ---------------------------------------------------------------------------
# cohort stats / branches
# ---------------------------------------------------------------------------

def _cohort_stats(values) -> dict:
    a = np.asarray(values, dtype=np.float64)
    st = p2._stats(a)
    st["wilcoxon_greater"] = p2._wilcoxon_one_sided_greater(a)
    return st


def _arm_label(st: dict, n_total: int) -> str:
    med = float(st["median"])
    npos = int(st["n_positive"])
    nneg = int(st["n_negative"])
    if med <= -CEILING and nneg >= 5:
        return "outperforms_c3"
    if med <= CEILING:
        return "closes_c3_gap"
    if med >= CEILING and npos >= 5:
        return "c3_better_by_margin"
    _ = n_total
    return "mixed"


def _primary_branch(st_env: dict) -> str:
    med = float(st_env["median"])
    npos = int(st_env["n_positive"])
    nneg = int(st_env["n_negative"])
    if med >= CEILING and npos >= 5:
        return "latent_survives_long_history"
    if med <= -CEILING and nneg >= 5:
        return "long_history_family_outperforms_c3"
    return "mixed_or_inconclusive"


def make_readout(risk1_new, risk2_new, risk1_ref, risk2_ref):
    arms_r1 = {arm: np.asarray(risk1_new[arm], dtype=np.float64) for arm in ARMS}
    arms_r2 = {arm: np.asarray(risk2_new[arm], dtype=np.float64) for arm in ARMS}
    C3 = np.asarray(risk1_ref["C3"], dtype=np.float64)
    C3_2 = np.asarray(risk2_ref["C3"], dtype=np.float64)
    refs1 = {arm: np.asarray(risk1_ref[arm], dtype=np.float64)
             for arm in REF_ARMS}
    refs2 = {arm: np.asarray(risk2_ref[arm], dtype=np.float64)
             for arm in REF_P2_ARMS}
    per_arm = {}
    for arm in ARMS:
        d3 = arms_r1[arm] - C3
        d3_2 = arms_r2[arm] - C3_2
        per_arm[arm] = {
            "mean_diff_vs_C3_1s": float(d3.mean()),
            "median_diff_vs_C3_1s": float(np.median(d3)),
            "mean_diff_vs_C2_1s": float((arms_r1[arm] - refs1["C2"]).mean()),
            "mean_diff_vs_C1_1s": float((arms_r1[arm] - refs1["C1"]).mean()),
            "mean_diff_vs_C5_1s": float((arms_r1[arm] - refs1["C5"]).mean()),
            "mean_diff_vs_C6_1s": float((arms_r1[arm] - refs1["C6"]).mean()),
            "mean_diff_vs_C3_2s": float(d3_2.mean()),
            "median_diff_vs_C3_2s": float(np.median(d3_2)),
            "risk1_minus_C3_per_unit": d3.tolist(),
            "risk1_minus_C2_per_unit": (arms_r1[arm] - refs1["C2"]).tolist(),
            "risk1_minus_C1_per_unit": (arms_r1[arm] - refs1["C1"]).tolist(),
            "risk1_minus_C5_per_unit": (arms_r1[arm] - refs1["C5"]).tolist(),
            "risk1_minus_C6_per_unit": (arms_r1[arm] - refs1["C6"]).tolist(),
            "risk2_minus_C3_per_unit": d3_2.tolist(),
        }
    env_stack = np.stack([arms_r1[arm] for arm in ARMS], axis=0)
    env_idx = np.argmin(env_stack, axis=0)
    env = env_stack[env_idx, np.arange(env_stack.shape[1])]
    env_arm = [ARMS[int(i)] for i in env_idx]
    env_diff = env - C3
    env2_stack = np.stack([arms_r2[arm] for arm in ARMS], axis=0)
    env2 = np.min(env2_stack, axis=0)
    env2_diff = env2 - C3_2
    env_counts = {arm: int(sum(1 for x in env_arm if x == arm)) for arm in ARMS}
    return {
        "arm_order": list(ARMS),
        "per_arm": per_arm,
        "envelope": {
            "env_risk1_per_unit": env.tolist(),
            "env_arm_per_unit": env_arm,
            "env_arm_counts": env_counts,
            "env_minus_C3_per_unit": env_diff.tolist(),
            "env_minus_C3_1s_mean": float(env_diff.mean()),
            "env_minus_C3_1s_median": float(np.median(env_diff)),
            "env_minus_C3_2s_mean": float(env2_diff.mean()),
        },
        "C3_risk1_per_unit": C3.tolist(),
        "C3_risk2_per_unit": C3_2.tolist(),
        "reference_risk1_per_unit": {arm: refs1[arm].tolist() for arm in REF_ARMS},
    }


# ---------------------------------------------------------------------------
# animal cell
# ---------------------------------------------------------------------------

def run_animal_cell(animal: str, skip_existing: bool = True) -> dict:
    _require(animal in ANIMALS, f"unknown animal {animal}")
    t0 = time.time()
    proto, proto_detail = load_protocol()
    art = verify_reference_artifacts(proto)
    _require(art["pass"], f"reference artifact SHA mismatch: {art['mismatches']}")
    out_path = _cell_path(animal)
    if skip_existing and out_path.exists():
        existing = json.loads(out_path.read_text())
        _require(existing.get("protocol_sha256") == PROTOCOL_SHA256,
                 f"existing cell protocol SHA mismatch {animal}")
        _require(existing.get("animal") == animal,
                 f"existing cell animal mismatch {animal}")
        print(f"skip existing {out_path.relative_to(contract.ROOT)}")
        return existing

    assets = p2.load_real_assets(animal, "bin250")
    Yfit = np.asarray(assets["fit_counts"], dtype=np.int64)
    Yev = np.asarray(assets["eval_counts"], dtype=np.int64)
    hist_full = np.vstack([Yfit, Yev])
    _require(Yfit.shape[0] == FIT_BINS and Yev.shape[0] == EVAL_BINS,
             f"panel geometry mismatch {animal}")
    T, n_units = Yfit.shape
    refs = load_reference_cells(animal, proto, assets)
    heldout = refs["heldout"]
    origins = refs["origins"]
    _require(len(heldout) == HELDOUT_N and len(origins) == N_ORIGINS,
             f"heldout/origins length mismatch {animal}")
    _require(all(0 <= int(x) < n_units for x in heldout),
             f"heldout index out of range {animal}")
    _require(min(origins) >= 1 and max(origins) + HORIZON <= hist_full.shape[0],
             f"origins out of range {animal}")

    refs_r1 = refs["risk1"]
    refs_r2 = refs["risk2"]

    logdt = np.log(DT)

    # ---- G-REPRO: legacy EWMA selection/scoring and H4 lags=4 ----
    legacy_sel = select_ewma_halflife(Yfit, DT, LEGACY_HL_MS)
    c1_arch = assets["c1_fit"]
    c1_alpha_diff = float(np.max(np.abs(
        legacy_sel["alpha"] - np.asarray(c1_arch["alpha"], dtype=np.float64))))
    c1_hl_diff = float(np.max(np.abs(
        legacy_sel["halflife_s"] - np.asarray(c1_arch["halflife_s"], dtype=np.float64))))
    c1_mubar_diff = float(np.max(np.abs(
        legacy_sel["mubar"] - np.asarray(c1_arch["mubar"], dtype=np.float64))))
    nll_c1_repro = score_ewma_panel(hist_full, legacy_sel["alpha"],
                                    legacy_sel["mubar"], heldout, origins,
                                    DT, N_GRID)
    risk1_c1_repro = nll_c1_repro[:, :H1S, :].mean(axis=(0, 1))
    c1_risk1_diff = float(np.max(np.abs(risk1_c1_repro - refs_r1["C1"])))

    Xown4_fit = mach.build_history_features(Yfit, LAGS)
    Xown4_full = mach.build_history_features(hist_full, LAGS)
    fits_c2_repro = fit_linear_multistep(Yfit, Xown4_fit, heldout, HORIZON, DT,
                                         ridge=GLM_RIDGE, h4_order=True)
    nll_c2_repro = score_linear_arm(hist_full, Xown4_full, heldout, origins,
                                    fits_c2_repro, DT, N_GRID)
    risk1_c2_repro = nll_c2_repro[:, :H1S, :].mean(axis=(0, 1))
    c2_risk1_diff = float(np.max(np.abs(risk1_c2_repro - refs_r1["C2"])))
    repro_gate = {
        "C1_selection_alpha_max_abs_diff": c1_alpha_diff,
        "C1_selection_halflife_s_max_abs_diff": c1_hl_diff,
        "C1_selection_mubar_max_abs_diff": c1_mubar_diff,
        "C1_risk1_max_abs_diff": c1_risk1_diff,
        "C2_H4_lags4_risk1_max_abs_diff": c2_risk1_diff,
        "tolerance": REPRO_TOL,
        "pass": bool(max(c1_alpha_diff, c1_hl_diff, c1_risk1_diff,
                         c2_risk1_diff) <= REPRO_TOL),
    }

    # ---- fit new arms ----
    nlls = {}
    bundles = {}
    fit_meta = {}

    # L1: extended EWMA
    sel_ext = select_ewma_halflife(Yfit, DT, EWMA_LONG_HL_MS)
    nll_L1 = score_ewma_panel(hist_full, sel_ext["alpha"], sel_ext["mubar"],
                              heldout, origins, DT, N_GRID)
    nlls["L1_EWMA_long"] = nll_L1
    bundles["L1_EWMA_long"] = {"alpha": sel_ext["alpha"],
                              "mubar": sel_ext["mubar"]}
    hl_heldout = sel_ext["halflife_s"][np.asarray(heldout, dtype=np.int64)]
    hl_vals, hl_counts = np.unique(sel_ext["halflife_s"], return_counts=True)
    fit_meta["L1_EWMA_long"] = {
        "half_life_grid_ms": list(EWMA_LONG_HL_MS),
        "halflife_s_per_heldout_unit": [float(x) for x in hl_heldout],
        "halflife_s_counts_all_units": {
            f"{float(v):g}": int(c) for v, c in zip(hl_vals, hl_counts)},
        "fit_params_finite": bool(np.isfinite(sel_ext["alpha"]).all()
                                  and np.isfinite(sel_ext["mubar"]).all()),
    }

    # L2/L3: H4 extended lags
    for arm, lags in (("L2_H4L16", 16), ("L3_H4L32", 32)):
        Xfit = mach.build_history_features(Yfit, lags)
        fits = fit_linear_multistep(Yfit, Xfit, heldout, HORIZON, DT,
                                    ridge=GLM_RIDGE)
        Xfull = mach.build_history_features(hist_full, lags)
        nll = score_linear_arm(hist_full, Xfull, heldout, origins, fits,
                               DT, N_GRID)
        nlls[arm] = nll
        bundles[arm] = {"lags": lags, "fits": fits}
        conv_false = int(sum(int(np.sum(~f["converged"])) for f in fits))
        fin = bool(all(np.isfinite(f["a"]).all() and np.isfinite(f["W"]).all()
                       for f in fits))
        fit_meta[arm] = {
            "lags": lags, "ridge": GLM_RIDGE,
            "n_fits": int(HORIZON * len(heldout)),
            "converged_false_count": conv_false,
            "fit_params_finite": fin,
        }

    # L4: multiscale EWMA + own lags
    mubar_fit = Yfit.mean(axis=0).astype(np.float64)
    Xms_fit = build_ms_features(Yfit, mubar_fit, MS_HL_S, LAGS, DT)
    fits_L4 = fit_linear_multistep(Yfit, Xms_fit, heldout, HORIZON, DT,
                                   ridge=GLM_RIDGE)
    Xms_full = build_ms_features(hist_full, mubar_fit, MS_HL_S, LAGS, DT)
    nll_L4 = score_linear_arm(hist_full, Xms_full, heldout, origins,
                              fits_L4, DT, N_GRID)
    nlls["L4_MSGLM"] = nll_L4
    bundles["L4_MSGLM"] = {"mubar": mubar_fit, "fits": fits_L4}
    conv_false_L4 = int(sum(int(np.sum(~f["converged"])) for f in fits_L4))
    fin_L4 = bool(all(np.isfinite(f["a"]).all() and np.isfinite(f["W"]).all()
                      for f in fits_L4))
    fit_meta["L4_MSGLM"] = {
        "lags": LAGS, "ewma_halflives_s": list(MS_HL_S),
        "feature_dim": LAGS + len(MS_HL_S), "ridge": GLM_RIDGE,
        "n_fits": int(HORIZON * len(heldout)),
        "converged_false_count": conv_false_L4,
        "fit_params_finite": fin_L4,
    }

    # R1/R2: recursive low-rank factor arms
    basis = wave1.fit_pca_basis(Yfit)
    for arm, p_lag in (("R1_RLF_AR1", 1), ("R2_RLF_AR4", 4)):
        rlf = fit_rlf_arm(Yfit, heldout, basis, p_lag, HORIZON, LAGS, DT)
        fits = rlf["fits"]
        nll = score_rlf_arm(hist_full, hist_full, basis, heldout, origins,
                            fits, p_lag, HORIZON, LAGS, DT)
        nlls[arm] = nll
        bundles[arm] = {"basis": basis, "p_lag": p_lag, "fits": fits}
        conv_false = int(sum(int(np.sum(~f["converged"])) for f in fits))
        fin = bool(all(np.isfinite(f["a"]).all() and np.isfinite(f["W"]).all()
                       and f["var"]["finite"] for f in fits))
        lam_all = [float(x) for f in fits for x in f["lambda"]]
        lam_counts = {}
        for lam in RIDGE_GRID:
            lam_counts[f"{float(lam):g}"] = int(sum(1 for x in lam_all if x == lam))
        fit_meta[arm] = {
            "rank": RANK, "own_lags": LAGS, "var_lags": p_lag,
            "var_ridge": VAR_RIDGE, "decoder_ridge_grid": list(RIDGE_GRID),
            "n_fits": int(HORIZON * len(heldout)),
            "converged_false_count": conv_false,
            "decoder_lambda_counts": lam_counts,
            "fit_params_finite": fin,
            "var_resid_ss_per_heldout_unit": [
                float(f["var"]["resid_ss"]) for f in fits],
            "var_n_rows_per_heldout_unit": [
                int(f["var"]["n_rows"]) for f in fits],
        }

    # ---- arm summaries ----
    arms_out = {}
    for arm in ARMS:
        arr = nlls[arm]
        risk1 = arr[:, :H1S, :].mean(axis=(0, 1))
        risk2 = arr[:, :H2S, :].mean(axis=(0, 1))
        per_lag = arr.mean(axis=(0, 2))
        per_origin1 = arr[:, :H1S, :].mean(axis=(1, 2))
        meta = dict(fit_meta[arm])
        arms_out[arm] = {
            "risk_1s_per_heldout_unit": [float(x) for x in risk1],
            "risk_2s_per_heldout_unit": [float(x) for x in risk2],
            "risk_1s_mean": float(risk1.mean()),
            "risk_1s_median": float(np.median(risk1)),
            "per_lag_mean_nll": [float(x) for x in per_lag],
            "per_origin_mean_1s_nll": [float(x) for x in per_origin1],
            "finite": bool(np.isfinite(arr).all()),
            "fit_meta": meta,
        }

    # ---- causal gate ----
    sample_oi = [int(i) for i in CAUSAL_ORIGIN_IDX]
    sample_r0 = [int(origins[i]) for i in sample_oi]
    causal_detail = {}
    causal_pass = True
    for arm in ARMS:
        maxdiff = 0.0
        for oi in sample_oi:
            r0 = int(origins[oi])
            pert = _perturb_panel(hist_full, r0)
            if arm == "L1_EWMA_long":
                b = bundles[arm]
                Sall_pert = mach.ewma_states(pert, b["alpha"], b["mubar"])
                ho = np.asarray(heldout, dtype=np.int64)
                obs = hist_full[r0:r0 + HORIZON][:, ho].astype(np.float64)
                nll_p = p2._ewma_predict_nll_safe(
                    Sall_pert[r0 - 1][ho], b["alpha"][ho], b["mubar"][ho],
                    obs, DT, N_GRID)
            elif arm in ("L2_H4L16", "L3_H4L32"):
                b = bundles[arm]
                Xpert = mach.build_history_features(pert, b["lags"])
                nll_p = _linear_origin_nll(hist_full, Xpert, heldout, r0,
                                           b["fits"], DT)
            elif arm == "L4_MSGLM":
                b = bundles[arm]
                Xpert = build_ms_features(pert, b["mubar"], MS_HL_S, LAGS, DT)
                nll_p = _linear_origin_nll(hist_full, Xpert, heldout, r0,
                                           b["fits"], DT)
            else:
                b = bundles[arm]
                nll_p = _rlf_origin_nll(hist_full, pert, b["basis"], heldout,
                                        r0, b["fits"], b["p_lag"], LAGS, DT)
            base = nlls[arm][oi]
            d = float(np.max(np.abs(nll_p - base)))
            maxdiff = max(maxdiff, d)
        causal_detail[arm] = maxdiff
        if maxdiff != 0.0:
            causal_pass = False
    causal_gate = {
        "sampled_origin_indices": sample_oi,
        "sampled_origins_r0": sample_r0,
        "max_abs_diff_per_arm": causal_detail,
        "max_abs_diff": float(max(causal_detail.values())),
        "perturbation": "(y*5+13)%997 at/after r0",
        "pass": bool(causal_pass),
    }

    # ---- G-FIN ----
    fin_all = bool(all(arms_out[arm]["finite"] for arm in ARMS)
                   and all(arms_out[arm]["fit_meta"]["fit_params_finite"]
                           for arm in ARMS))
    conv_false_detail = {
        arm: int(arms_out[arm]["fit_meta"].get("converged_false_count", 0))
        for arm in ARMS}
    fin_gate = {
        "all_nll_finite": bool(all(arms_out[arm]["finite"] for arm in ARMS)),
        "all_fit_params_finite": bool(all(
            arms_out[arm]["fit_meta"]["fit_params_finite"] for arm in ARMS)),
        "converged_false_counts": conv_false_detail,
        "pass": fin_all,
    }

    # ---- readout ----
    risk1_new = {arm: np.asarray(arms_out[arm]["risk_1s_per_heldout_unit"],
                                 dtype=np.float64) for arm in ARMS}
    risk2_new = {arm: np.asarray(arms_out[arm]["risk_2s_per_heldout_unit"],
                                 dtype=np.float64) for arm in ARMS}
    readout = make_readout(risk1_new, risk2_new, refs_r1, refs_r2)

    gates = {
        "G-PROTO": proto_detail,
        "G-DATA": {**refs["g_data"],
                   "reference_artifacts_checked": art["n_checked"],
                   "reference_artifacts_shas": art["checked_sha256"],
                   "pass": bool(refs["g_data"]["pass"] and art["pass"])},
        "G-REF": refs["g_ref"],
        "G-REPRO": repro_gate,
        "G-FIN": fin_gate,
        "G-CAUSAL": causal_gate,
    }
    all_gates = bool(all(g["pass"] for g in gates.values()))
    cell = {
        "schema": CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_path": PROTOCOL_PATH,
        "design_doc": proto["design_doc"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "animal": animal,
        "resolution": "bin250",
        "n_units": int(n_units),
        "geometry": {
            "dt": DT, "fit_bins": FIT_BINS, "eval_bins": EVAL_BINS,
            "total_bins": int(hist_full.shape[0]), "lags": LAGS,
            "horizon_bins": HORIZON, "h1s_bins": H1S, "h2s_bins": H2S,
            "n_grid": N_GRID, "n_origins": N_ORIGINS,
            "heldout_n": HELDOUT_N,
        },
        "heldout_indices": [int(x) for x in heldout],
        "origins_r0_abs": [int(x) for x in origins],
        "provenance": assets["provenance"],
        "arms": arms_out,
        "references": {
            "risk1_per_unit": {arm: [float(x) for x in refs_r1[arm]]
                               for arm in REF_ARMS},
            "risk2_per_unit": {arm: [float(x) for x in refs_r2[arm]]
                               for arm in REF_P2_ARMS},
            "risk1_C3_wave1_ref_per_unit": [
                float(x) for x in refs_r1["C3_wave1_ref"]],
            "p2_cell_sha256": refs["p2_cell_sha256"],
            "wave1_cell_sha256": refs["wave1_cell_sha256"],
            "p2_protocol_sha256": refs["p2_protocol_sha256"],
            "wave1_protocol_sha256": refs["wave1_protocol_sha256"],
        },
        "readout": readout,
        "gates": gates,
        "all_gates_pass": all_gates,
        "finite_all": fin_all,
        "score_seconds": float(time.time() - t0),
    }
    if not all_gates:
        failed = [k for k, g in gates.items() if not g["pass"]]
        print(f"WARNING gates failed for {animal}: {failed}")
    _write_json(out_path, cell)
    print(f"wrote {out_path.relative_to(contract.ROOT)} seconds={cell['score_seconds']:.3f} all_gates_pass={all_gates}")
    for arm in ARMS:
        r = readout["per_arm"][arm]
        print(f"  {arm:14s} E_vs_C3={r['mean_diff_vs_C3_1s']:+.6e} conv_false={fit_meta[arm].get('converged_false_count', 0)}")
    env = readout["envelope"]
    print(f"  ENV           E_vs_C3={env['env_minus_C3_1s_mean']:+.6e} arms={env['env_arm_counts']}")
    return cell


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------

def _load_cells_strict(proto, art):
    _require(art["pass"], f"reference artifact check failed: {art['mismatches']}")
    cells = {}
    for animal in ANIMALS:
        p = _cell_path(animal)
        _require(p.exists(), f"missing cell {p.relative_to(contract.ROOT)}")
        cell = json.loads(p.read_text())
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256,
                 f"cell protocol SHA mismatch {animal}")
        _require(cell.get("animal") == animal, f"cell animal mismatch {animal}")
        _require(cell.get("schema") == CELL_SCHEMA,
                 f"cell schema mismatch {animal}")
        _require(cell.get("scored") is False and cell.get("promotion") == "none",
                 f"cell scored/promotion flag mismatch {animal}")
        cells[animal] = cell
    return cells


def _cohort_from_cells(cells):
    per_animal = {}
    for animal in ANIMALS:
        cell = cells[animal]
        r = cell["readout"]
        per_animal[animal] = {
            "E_env_vs_C3_1s": float(r["envelope"]["env_minus_C3_1s_mean"]),
            "E_env_vs_C3_2s": float(r["envelope"]["env_minus_C3_2s_mean"]),
            "env_arm_counts": dict(r["envelope"]["env_arm_counts"]),
            "per_arm": {
                arm: {
                    "E_arm_vs_C3_1s": float(r["per_arm"][arm]["mean_diff_vs_C3_1s"]),
                    "E_arm_vs_C3_1s_median_unit": float(r["per_arm"][arm]["median_diff_vs_C3_1s"]),
                    "E_arm_vs_C2_1s": float(r["per_arm"][arm]["mean_diff_vs_C2_1s"]),
                    "E_arm_vs_C1_1s": float(r["per_arm"][arm]["mean_diff_vs_C1_1s"]),
                    "E_arm_vs_C5_1s": float(r["per_arm"][arm]["mean_diff_vs_C5_1s"]),
                    "E_arm_vs_C6_1s": float(r["per_arm"][arm]["mean_diff_vs_C6_1s"]),
                    "E_arm_vs_C3_2s": float(r["per_arm"][arm]["mean_diff_vs_C3_2s"]),
                }
                for arm in ARMS
            },
        }
    cohort = {"per_arm": {}, "envelope": {}}
    for arm in ARMS:
        cohort["per_arm"][arm] = {
            "E_arm_vs_C3_1s": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C3_1s"] for a in ANIMALS]),
            "E_arm_vs_C3_1s_median_unit": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C3_1s_median_unit"] for a in ANIMALS]),
            "E_arm_vs_C2_1s": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C2_1s"] for a in ANIMALS]),
            "E_arm_vs_C1_1s": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C1_1s"] for a in ANIMALS]),
            "E_arm_vs_C5_1s": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C5_1s"] for a in ANIMALS]),
            "E_arm_vs_C6_1s": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C6_1s"] for a in ANIMALS]),
            "E_arm_vs_C3_2s": _cohort_stats(
                [per_animal[a]["per_arm"][arm]["E_arm_vs_C3_2s"] for a in ANIMALS]),
        }
    cohort["envelope"]["E_env_vs_C3_1s"] = _cohort_stats(
        [per_animal[a]["E_env_vs_C3_1s"] for a in ANIMALS])
    cohort["envelope"]["E_env_vs_C3_2s"] = _cohort_stats(
        [per_animal[a]["E_env_vs_C3_2s"] for a in ANIMALS])
    labels = {arm: _arm_label(cohort["per_arm"][arm]["E_arm_vs_C3_1s"], len(ANIMALS))
              for arm in ARMS}
    branch = _primary_branch(cohort["envelope"]["E_env_vs_C3_1s"])
    branch_detail = {
        "branch": branch,
        "ceiling_nats_bin": CEILING,
        "median_E_env_vs_C3_1s": float(cohort["envelope"]["E_env_vs_C3_1s"]["median"]),
        "n_positive_E_env": int(cohort["envelope"]["E_env_vs_C3_1s"]["n_positive"]),
        "n_negative_E_env": int(cohort["envelope"]["E_env_vs_C3_1s"]["n_negative"]),
        "n_animals": len(ANIMALS),
        "arm_labels": labels,
    }
    return per_animal, cohort, labels, branch, branch_detail


def run_aggregate() -> dict:
    t0 = time.time()
    proto, proto_detail = load_protocol()
    art = verify_reference_artifacts(proto)
    cells = _load_cells_strict(proto, art)
    all_gates_pass = bool(all(cells[a].get("all_gates_pass") for a in ANIMALS))
    per_animal, cohort, labels, branch, branch_detail = _cohort_from_cells(cells)
    gates_summary = {
        animal: {g: bool(cells[animal]["gates"][g]["pass"])
                 for g in sorted(cells[animal]["gates"].keys())}
        for animal in ANIMALS
    }
    score = {
        "schema": SCORE_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_detail["protocol_recalculated_sha256"],
        "protocol_path": PROTOCOL_PATH,
        "design_doc": proto["design_doc"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "animals": list(ANIMALS),
        "arms": list(ARMS),
        "cell_paths": {a: f"{CELL_DIR}/{a}_long_history_cell.json" for a in ANIMALS},
        "reference_artifacts": proto["reference_artifacts"],
        "per_animal": per_animal,
        "cohort": cohort,
        "arm_descriptive_labels": labels,
        "primary_branch": branch,
        "branch_readout": branch_detail,
        "all_gates_pass": all_gates_pass,
        "gates_summary": gates_summary,
        "gate_names": {a: sorted(cells[a]["gates"].keys()) for a in ANIMALS},
        "converged_false_counts": {
            a: {arm: int(cells[a]["arms"][arm]["fit_meta"].get(
                "converged_false_count", 0)) for arm in ARMS}
            for a in ANIMALS
        },
        "disclosures": proto["disclosures"],
        "non_goals": proto["non_goals"],
        "aggregate_seconds": float(time.time() - t0),
    }
    out_path = contract.ROOT / SCORE_PATH
    _write_json(out_path, score)
    print(f"wrote {out_path.relative_to(contract.ROOT)} branch={branch} all_gates_pass={all_gates_pass}")
    print("envelope stats:", {k: cohort["envelope"]["E_env_vs_C3_1s"][k] for k in
                               ("median", "mean", "n_positive", "n_negative", "min", "max")})
    print("wilcoxon:", cohort["envelope"]["E_env_vs_C3_1s"]["wilcoxon_greater"])
    for arm in ARMS:
        st = cohort["per_arm"][arm]["E_arm_vs_C3_1s"]
        print(f"  {arm:14s} med={st['median']:+.6e} mean={st['mean']:+.6e} "
              f"pos={st['n_positive']} neg={st['n_negative']} p={st['wilcoxon_greater']['p_greater_exact']:.6g} label={labels[arm]}")
    return score


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def run_validate() -> dict:
    proto, proto_detail = load_protocol()
    art = verify_reference_artifacts(proto)
    cells = _load_cells_strict(proto, art)
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.exists(), f"missing score {SCORE_PATH}")
    score = json.loads(score_path.read_text())
    _require(score.get("protocol_sha256") == PROTOCOL_SHA256,
             "score protocol SHA mismatch")

    readout_detail = {}
    agg_max_diff = 0.0
    all_cells_protocol_sha = True
    all_gates_pass = True
    gate_names = {}
    for animal in ANIMALS:
        cell = cells[animal]
        all_cells_protocol_sha = bool(
            all_cells_protocol_sha
            and cell["protocol_sha256"] == PROTOCOL_SHA256
            and cell["gates"]["G-PROTO"]["protocol_recalculated_sha256"] == PROTOCOL_SHA256)
        gates_ok = bool(all(g["pass"] for g in cell["gates"].values()))
        all_gates_pass = bool(all_gates_pass and gates_ok)
        gate_names[animal] = sorted(cell["gates"].keys())
        risk1_new = {arm: np.asarray(cell["arms"][arm]["risk_1s_per_heldout_unit"],
                                     dtype=np.float64) for arm in ARMS}
        risk2_new = {arm: np.asarray(cell["arms"][arm]["risk_2s_per_heldout_unit"],
                                     dtype=np.float64) for arm in ARMS}
        risk1_ref = {arm: np.asarray(cell["references"]["risk1_per_unit"][arm],
                                     dtype=np.float64) for arm in REF_ARMS}
        risk2_ref = {arm: np.asarray(cell["references"]["risk2_per_unit"][arm],
                                     dtype=np.float64)
                     for arm in REF_P2_ARMS}
        re_readout = make_readout(risk1_new, risk2_new, risk1_ref, risk2_ref)
        stored = cell["readout"]
        diffs = []
        diffs.append(abs(re_readout["envelope"]["env_minus_C3_1s_mean"]
                         - stored["envelope"]["env_minus_C3_1s_mean"]))
        diffs.append(abs(re_readout["envelope"]["env_minus_C3_2s_mean"]
                         - stored["envelope"]["env_minus_C3_2s_mean"]))
        env_diff_arr = np.asarray(re_readout["envelope"]["env_minus_C3_per_unit"])
        stored_env_arr = np.asarray(stored["envelope"]["env_minus_C3_per_unit"])
        diffs.append(float(np.max(np.abs(env_diff_arr - stored_env_arr))))
        for arm in ARMS:
            diffs.append(abs(re_readout["per_arm"][arm]["mean_diff_vs_C3_1s"]
                             - stored["per_arm"][arm]["mean_diff_vs_C3_1s"]))
            for key in ("mean_diff_vs_C2_1s", "mean_diff_vs_C1_1s",
                        "mean_diff_vs_C5_1s", "mean_diff_vs_C6_1s",
                        "mean_diff_vs_C3_2s"):
                diffs.append(abs(re_readout["per_arm"][arm][key]
                                 - stored["per_arm"][arm][key]))
            arr_new = np.asarray(
                re_readout["per_arm"][arm]["risk1_minus_C3_per_unit"])
            arr_old = np.asarray(
                stored["per_arm"][arm]["risk1_minus_C3_per_unit"])
            diffs.append(float(np.max(np.abs(arr_new - arr_old))))
        dmax = float(max(diffs)) if diffs else 0.0
        readout_detail[animal] = {"max_abs_diff": dmax, "gates_ok": gates_ok}
        agg_max_diff = max(agg_max_diff, dmax)

    per_animal, cohort, labels, branch, branch_detail = _cohort_from_cells(cells)
    delta_diffs = []
    for arm in ARMS:
        for key in ("E_arm_vs_C3_1s", "E_arm_vs_C3_1s_median_unit",
                    "E_arm_vs_C2_1s", "E_arm_vs_C1_1s",
                    "E_arm_vs_C5_1s", "E_arm_vs_C6_1s", "E_arm_vs_C3_2s"):
            re_st = cohort["per_arm"][arm][key]
            st_st = score["cohort"]["per_arm"][arm][key]
            for field in ("median", "mean", "min", "max", "n_positive",
                          "n_negative"):
                delta_diffs.append(abs(float(re_st[field]) - float(st_st[field])))
            delta_diffs.append(abs(float(re_st["wilcoxon_greater"]["p_greater_exact"])
                                    - float(st_st["wilcoxon_greater"]["p_greater_exact"])))
            vals_re = np.asarray(re_st["values"], dtype=np.float64)
            vals_st = np.asarray(st_st["values"], dtype=np.float64)
            delta_diffs.append(float(np.max(np.abs(vals_re - vals_st))))
    for key in ("E_env_vs_C3_1s", "E_env_vs_C3_2s"):
        re_st = cohort["envelope"][key]
        st_st = score["cohort"]["envelope"][key]
        for field in ("median", "mean", "min", "max", "n_positive", "n_negative"):
            delta_diffs.append(abs(float(re_st[field]) - float(st_st[field])))
        delta_diffs.append(abs(float(re_st["wilcoxon_greater"]["p_greater_exact"])
                                - float(st_st["wilcoxon_greater"]["p_greater_exact"])))
        vals_re = np.asarray(re_st["values"], dtype=np.float64)
        vals_st = np.asarray(st_st["values"], dtype=np.float64)
        delta_diffs.append(float(np.max(np.abs(vals_re - vals_st))))
    # per-animal score readouts
    for animal in ANIMALS:
        for arm in ARMS:
            for key in ("E_arm_vs_C3_1s", "E_arm_vs_C2_1s", "E_arm_vs_C1_1s",
                        "E_arm_vs_C5_1s", "E_arm_vs_C6_1s", "E_arm_vs_C3_2s"):
                delta_diffs.append(abs(float(per_animal[animal]["per_arm"][arm][key])
                                        - float(score["per_animal"][animal]["per_arm"][arm][key])))
        for key in ("E_env_vs_C3_1s", "E_env_vs_C3_2s"):
            delta_diffs.append(abs(float(per_animal[animal][key])
                                    - float(score["per_animal"][animal][key])))
    delta_max_diff = float(max(delta_diffs)) if delta_diffs else 0.0

    branch_ok = bool(
        score["primary_branch"] == branch
        and score["arm_descriptive_labels"] == labels
        and score["branch_readout"]["branch"] == branch
        and score["branch_readout"]["median_E_env_vs_C3_1s"]
        == branch_detail["median_E_env_vs_C3_1s"]
        and score["branch_readout"]["n_positive_E_env"]
        == branch_detail["n_positive_E_env"]
        and score["branch_readout"]["n_negative_E_env"]
        == branch_detail["n_negative_E_env"]
    )
    reference_artifacts_ok = bool(
        art["pass"]
        and all(c["gates"]["G-DATA"]["pass"] for c in cells.values())
        and all(c["gates"]["G-REF"]["pass"] for c in cells.values()))
    repro_ok = bool(all(c["gates"]["G-REPRO"]["pass"] for c in cells.values()))
    causal_ok = bool(all(c["gates"]["G-CAUSAL"]["pass"] for c in cells.values()))
    fin_ok = bool(all(c["gates"]["G-FIN"]["pass"] for c in cells.values()))
    agg_ok = bool(agg_max_diff <= 1e-12)
    delta_ok = bool(delta_max_diff <= 1e-12)
    all_ok = bool(
        all_cells_protocol_sha and all_gates_pass and branch_ok
        and reference_artifacts_ok and repro_ok and causal_ok and fin_ok
        and agg_ok and delta_ok
    )
    validation = {
        "schema": VALIDATION_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_detail["protocol_recalculated_sha256"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "reference_artifacts": art,
        "checks": {
            "all_cells_protocol_sha": all_cells_protocol_sha,
            "all_gates_pass": all_gates_pass,
            "gate_names": gate_names,
            "readout_recompute": readout_detail,
            "aggregate_recompute_max_abs_diff": agg_max_diff,
            "aggregate_recompute_ok": agg_ok,
            "score_recompute_max_abs_diff": delta_max_diff,
            "score_recompute_ok": delta_ok,
            "branch_readout_ok": branch_ok,
            "reference_artifacts_ok": reference_artifacts_ok,
            "repro_ok": repro_ok,
            "causal_ok": causal_ok,
            "fin_ok": fin_ok,
            "all_pass": all_ok,
        },
        "aggregate_recompute_max_abs_diff": agg_max_diff,
        "delta_max_diff": delta_max_diff,
        "all_pass": all_ok,
        "primary_branch": branch,
        "arm_descriptive_labels": labels,
    }
    out_path = contract.ROOT / VALIDATION_PATH
    _write_json(out_path, validation)
    print(f"wrote {out_path.relative_to(contract.ROOT)} all_pass={all_ok} "
          f"agg_max_diff={agg_max_diff} delta_max_diff={delta_max_diff}")
    return validation


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "animal-cell", "aggregate", "validate"])
    ap.add_argument("animal", nargs="?")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        proto, info = load_protocol()
        art = verify_reference_artifacts(proto)
        print(json.dumps({"G-PROTO": info, "reference_artifacts": {
            "n_checked": art["n_checked"], "pass": art["pass"],
            "mismatches": art["mismatches"]}}, indent=1, sort_keys=True))
        _require(art["pass"], "reference artifact SHA mismatch")
    elif args.cmd == "animal-cell":
        _require(args.animal in ANIMALS, f"animal required; one of {ANIMALS}")
        run_animal_cell(args.animal)
    elif args.cmd == "aggregate":
        run_aggregate()
    elif args.cmd == "validate":
        run_validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
