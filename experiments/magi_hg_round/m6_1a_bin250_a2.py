"""M6-1A bin250 A2 simulation attribution gate (geometry mirror of v3).

New sibling of the frozen ``m6_1a_gate_a2_v3.py``.  The v3 file is not
modified; its machinery (H0/H1/H3/H4/H5N scoring, PLDS/GLM truth generators,
verdict criteria) is reused verbatim with only the geometry parameters switched
to bin250 (protocol ``results/magi_hg/m6_1a_bin250_a2_protocol.json``):

  dt = 0.25 s, T_FIT = 440, T_EVAL = 280, LAGS = 4, H = 8 (2 s horizon),
  K = 4, N_UNITS = 20, seeds {101, 202, 303} x {PLDS-truth, GLM-truth}.

Seconds-equivalent reparameterizations of v3 hard-coded 50 ms geometry:
  * T_FIT/T_EVAL: 2200x50 ms = 110 s -> 440x250 ms = 110 s;
                  1400x50 ms = 70 s  -> 280x250 ms = 70 s.
  * LAGS/H: frozen resolution table values (4 lags, 8 bins = 2 s).
  * Origin grid: N_ORIGINS = 24 (unchanged count), spacing preserved in SECONDS
    (2.0 s -> 40 bins at 50 ms, 8 bins at 250 ms), so origins cover the same
    0..48 s window of the 70 s eval split.
  * 1 s endpoint: int(round(1.0 / dt)) = 4 bins at 250 ms (20 at 50 ms).
  * MC_DRAWS = 256 and N_GRID = 200 are count-lattice/MC constants frozen by
    the parent protocol, not time-resolution geometry; kept unchanged.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import m6_plds
from . import m6_count_lds_v3 as v3
from . import m6_1a_machinery_v3 as mach
from . import m6_1a_gate_a2_v3 as v3gate
from .m6_count_lds_v3 import simulate_plds

PROTOCOL_PATH = "results/magi_hg/m6_1a_bin250_a2_protocol.json"
PROTOCOL_SHA256 = "ca0fcb3420187dd7b92d2f927ada512d3a8d65072e54f8e76dd9660f9a44691f"
OUT_DIR = Path("results/magi_hg/m6_1a_bin250_a2_cells")
RESULTS_PATH = Path("results/magi_hg/m6_1a_bin250_a2_gate.json")

K = 4
N_UNITS = 20
T_FIT = 440
T_EVAL = 280
DT = 0.25
LAGS = 4
H = 8  # 2 s at 250 ms
N_ORIGINS = 24
ORIGIN_SPACING_S = 2.0
ORIGIN_SPACING = int(round(ORIGIN_SPACING_S / DT))  # 8 bins = 2 s
MC_DRAWS = 256
N_GRID = 200
CEILING = 2e-4
SEEDS = (101, 202, 303)


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_protocol() -> dict:
    p = contract.ROOT / PROTOCOL_PATH
    _require(p.exists(), f"protocol missing {PROTOCOL_PATH}")
    blob = p.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    _require(sha == PROTOCOL_SHA256, f"protocol sha mismatch: {sha} != frozen {PROTOCOL_SHA256}")
    proto = json.loads(blob)
    geo = proto["geometry"]
    _require(geo["bin_ms"] == int(round(DT * 1000)), "protocol bin_ms mismatch")
    _require(float(geo["dt"]) == DT, "protocol dt mismatch")
    _require(int(geo["t_fit_bins"]) == T_FIT, "protocol t_fit_bins mismatch")
    _require(int(geo["t_eval_bins"]) == T_EVAL, "protocol t_eval_bins mismatch")
    _require(int(geo["history_lags"]) == LAGS, "protocol history_lags mismatch")
    _require(int(geo["horizon_bins"]) == H, "protocol horizon_bins mismatch")
    _require(int(geo["latent_k"]) == K, "protocol latent_k mismatch")
    _require(int(proto["grid"]["n_units"]) == N_UNITS, "protocol n_units mismatch")
    _require(tuple(proto["grid"]["plds_truth_seeds"]) == SEEDS, "protocol plds seeds mismatch")
    _require(tuple(proto["grid"]["glm_truth_seeds"]) == SEEDS, "protocol glm seeds mismatch")
    _require(float(proto["criteria"]["ceiling_nats_per_bin"]) == CEILING, "protocol ceiling mismatch")
    return proto


def _plds_truth(rng):
    A = np.eye(K) * 0.95 + rng.standard_normal((K, K)) * 0.03
    ev = np.linalg.eigvals(A)
    A *= 0.95 / max(1e-9, float(np.abs(ev).max()))
    Q = np.eye(K) * 0.02
    C = rng.standard_normal((N_UNITS, K)) * 0.35
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), N_UNITS))
    b = np.log(rates)
    return {"A": A, "Q": Q, "C": C, "b": b, "mu0": np.zeros(K), "V0": np.eye(K) * 0.05}


def _glm_truth(rng):
    """Sparse stable per-unit history kernels: negative-sum weights (burst-
    suppressive refractory-like dynamics), stationary by construction."""
    W = np.zeros((N_UNITS, LAGS))
    for i in range(N_UNITS):
        n_terms = int(rng.integers(1, 4))
        for _ in range(n_terms):
            lag = int(rng.integers(0, LAGS))
            sign = -1.0 if rng.random() < 0.7 else 1.0
            mag = float(rng.uniform(0.1, 0.5)) * sign
            W[i, lag] += mag
        pos_sum = W[i][W[i] > 0].sum()
        if pos_sum > 0.6:
            W[i][W[i] > 0] *= 0.6 / pos_sum
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), N_UNITS))
    a = np.log(rates) - np.log(DT)
    return {"a": a, "W": W}


def simulate_glm_panel(truth, T, dt, rng):
    """Per-unit sparse-history GLM panel generator.

    Reparameterized from frozen v3: v3 stacked Y[t] via ``np.vstack`` on an
    Xhist allocated as ``(N_UNITS, LAGS)``, which only ran because the v3
    geometry had N_UNITS == LAGS == 20 (square coupling); the row shift mixed
    time rows with the unit axis.  Here Xhist is kept explicitly per unit x
    lag and shifted along the lag axis, matching the documented generative
    law eta_i = a_i + sum_l W[i,l] * log1p(y_i history lag l).
    """
    Y = np.zeros((T, N_UNITS))
    n_lags = truth["W"].shape[1]
    Xhist = np.zeros((N_UNITS, n_lags))
    for t in range(T):
        eta = truth["a"] + np.einsum('nl,nl->n', np.log1p(Xhist), truth["W"])
        mu = dt * np.exp(np.clip(eta, -30, 30))
        Y[t] = rng.poisson(mu)
        if n_lags > 1:
            Xhist[:, 1:] = Xhist[:, :-1]
        Xhist[:, 0] = Y[t]
    return Y


def gate_score_panel_v3(Yfit, Yev, params_plds, seedbase) -> dict:
    """Fit v3 comparator arms on Yfit, score all arms at origins over Yev."""
    dt = DT
    ewma = mach.ewma_select_halflife(Yfit, dt)
    glm = mach.fit_direct_multistep(Yfit, dt, LAGS, H)
    h5n = mach.fit_h5n_direct(Yfit, params_plds, dt, LAGS, H)

    fit_bins = Yfit.shape[0]
    hist_full = np.vstack([Yfit, Yev])
    _, _, sm, sP = m6_plds._filter_history(hist_full.astype(np.float64), params_plds,
                                           'poisson', dt, return_series=True)
    Xfull = mach.build_history_features(hist_full, LAGS)
    Sall = mach.ewma_states(hist_full, ewma["alpha"], ewma["mubar"])

    n = N_UNITS
    arms = ["H0", "H1", "H3", "H4", "H5N"]
    lag_nll = {a: np.zeros((N_ORIGINS, H)) for a in arms}
    rates_h0 = Yfit.mean(axis=0) / dt
    h0_pmf = v3.poisson_homogeneous_pmf(rates_h0, dt, N_GRID)

    starts = np.arange(0, N_ORIGINS) * ORIGIN_SPACING
    for oi, start in enumerate(starts):
        r0 = fit_bins + start
        if r0 + H > hist_full.shape[0]:
            raise ValueError("panel too short for origin grid")
        obs_rows = hist_full[r0:r0 + H].astype(np.int64)
        capped_obs = np.minimum(obs_rows, N_GRID)
        state_idx = r0 - 1
        x_origin = Xfull[r0]
        seed = seedbase + oi * 7919

        nll_h0 = np.zeros((H, n))
        for b in range(H):
            nll_h0[b] = -np.log(h0_pmf[np.arange(n), capped_obs[b]])
        lag_nll["H0"][oi] = nll_h0.mean(axis=1)

        nll_h1 = mach.ewma_predict_nll(Sall[state_idx], ewma["alpha"], ewma["mubar"],
                                       obs_rows, dt, N_GRID)
        lag_nll["H1"][oi] = nll_h1.mean(axis=1)

        res_p = m6_plds.predictive_count_pmf(
            {"params": params_plds, "z_mean": sm[state_idx][None, :],
             "z_var": sP[state_idx][None, :, :], "arm": 'poisson', "dt": dt},
            None, H, N_GRID, seed, MC_DRAWS)
        nll_h3 = np.zeros((H, n))
        for b in range(H):
            nll_h3[b] = -np.log(np.maximum(res_p[b, np.arange(n), capped_obs[b]], 1e-300))
        lag_nll["H3"][oi] = nll_h3.mean(axis=1)

        lag_nll["H4"][oi] = mach.direct_multistep_nll(
            glm["a"], glm["W"], x_origin, obs_rows, dt, N_GRID).mean(axis=1)

        res_h5n = mach.h5n_predictive_pmf(
            params_plds, h5n["W"], sm[state_idx], sP[state_idx], x_origin,
            dt, H, N_GRID, seed, MC_DRAWS)
        nll_h5n = np.zeros((H, n))
        for b in range(H):
            nll_h5n[b] = -np.log(np.maximum(res_h5n[b, np.arange(n), capped_obs[b]], 1e-300))
        lag_nll["H5N"][oi] = nll_h5n.mean(axis=1)

    h1s = int(round(1.0 / dt))
    out = {"per_lag": {a: lag_nll[a].mean(axis=0).tolist() for a in arms},
           "mean_nll_1s": {a: float(lag_nll[a][:, :h1s].mean()) for a in arms}}
    out["endpoints_1s"] = {
        "H3_minus_H1": out["mean_nll_1s"]["H3"] - out["mean_nll_1s"]["H1"],
        "H3_minus_H4": out["mean_nll_1s"]["H3"] - out["mean_nll_1s"]["H4"],
        "H4_minus_H1": out["mean_nll_1s"]["H4"] - out["mean_nll_1s"]["H1"],
        "H5N_minus_H3": out["mean_nll_1s"]["H5N"] - out["mean_nll_1s"]["H3"],
    }
    return out


def run_cell(seed: int, truth_kind: str) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if truth_kind == "plds":
        truth = _plds_truth(rng)
        Y, zt = simulate_plds(truth, T_FIT + T_EVAL, DT, seed + 7)
    else:
        truth = _glm_truth(rng)
        Y = simulate_glm_panel(truth, T_FIT + T_EVAL, DT, rng)
    Y = np.asarray(Y, dtype=np.int64)
    Yfit, Yev = Y[:T_FIT], Y[T_FIT:]

    emcfg = {"max_iterations": 50, "rel_tol": 1e-5}
    res = m6_plds.fit_plds(Yfit.astype(np.float64), K, DT, 'poisson', emcfg,
                           np.random.default_rng(seed + 13))
    params = res["params"]
    scored = gate_score_panel_v3(Yfit, Yev, params, seedbase=seed * 1000 + 17)
    return {"seed": seed, "truth": truth_kind, "scored": scored,
            "protocol_sha256": PROTOCOL_SHA256,
            "em_iterations": int(res.get("em_iterations", -1)),
            "seconds": round(time.time() - t0, 1)}


def worker_main(seed: int, truth_kind: str):
    load_protocol()  # refuse to execute unless protocol bytes match the pin
    _require(truth_kind in ("plds", "glm"), f"bad truth kind {truth_kind}")
    _require(seed in SEEDS, f"seed {seed} not in frozen grid {SEEDS}")
    out = run_cell(seed, truth_kind)
    d = contract.ROOT / OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"a2_{truth_kind}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[a2-bin250] {truth_kind} seed {seed} done in {out['seconds']}s", flush=True)


def _verdicts_from_cells(rows: list[dict]) -> dict:
    """Apply the corrected A2 criteria to a set of scored cells."""
    verdicts = {}
    for truth in ("plds", "glm"):
        sub = [r for r in rows if r["truth"] == truth]
        if not sub:
            continue
        if truth == "plds":
            e_h1 = np.array([r["scored"]["endpoints_1s"]["H3_minus_H1"] for r in sub], float)
            e_h4 = np.array([r["scored"]["endpoints_1s"]["H3_minus_H4"] for r in sub], float)
            med_h1 = float(np.median(e_h1))
            med_h4 = float(np.median(e_h4))
            verdicts["plds"] = {
                "criterion": "median_seeds(H3-H1) <= +CEILING AND median_seeds(H3-H4) <= +CEILING "
                             "(negative = H3 better; true latent arm must not be worse than cheap arms)",
                "H3_minus_H1_median": med_h1,
                "H3_minus_H4_median": med_h4,
                "ceiling": CEILING,
                "pass": bool(med_h1 <= CEILING and med_h4 <= CEILING),
                "per_seed_endpoints": {str(r["seed"]): r["scored"]["endpoints_1s"] for r in sub},
            }
        else:
            e = np.array([r["scored"]["endpoints_1s"]["H3_minus_H4"] for r in sub], float)
            med = float(np.median(e))
            verdicts["glm"] = {
                "criterion": "median_seeds(H3-H4) >= -CEILING "
                             "(negative = H3 better; misspecified latent must not beat true history)",
                "H3_minus_H4_median": med,
                "ceiling": CEILING,
                "pass": bool(med >= -CEILING),
                "per_seed_endpoints": {str(r["seed"]): r["scored"]["endpoints_1s"] for r in sub},
            }
    return verdicts


def _bitwise_equal(a, b, path="") -> tuple[bool, list[str]]:
    """Exact structural equality, with float comparison on IEEE-754 bit patterns."""
    diffs: list[str] = []
    if isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not type(b) or a != b:
            diffs.append(f"{path}: bool {a!r} != {b!r}")
        return (not diffs), diffs
    if isinstance(a, float) or isinstance(b, float):
        ok_type = isinstance(a, float) and isinstance(b, float)
        if not ok_type:
            diffs.append(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
        elif struct.pack(">d", a) != struct.pack(">d", b):
            diffs.append(f"{path}: float bits {a!r} != {b!r}")
        return (not diffs), diffs
    if isinstance(a, dict):
        if not isinstance(b, dict):
            diffs.append(f"{path}: dict != {type(b).__name__}")
            return False, diffs
        if set(a.keys()) != set(b.keys()):
            diffs.append(f"{path}: keys differ {sorted(set(a) - set(b))} / {sorted(set(b) - set(a))}")
            return False, diffs
        for k in a:
            ok, d = _bitwise_equal(a[k], b[k], f"{path}.{k}" if path else str(k))
            diffs.extend(d)
            if not ok:
                break
        return (not diffs), diffs
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            diffs.append(f"{path}: list len/type differs")
            return False, diffs
        for i, (x, y) in enumerate(zip(a, b)):
            ok, d = _bitwise_equal(x, y, f"{path}[{i}]")
            diffs.extend(d)
            if not ok:
                break
        return (not diffs), diffs
    if type(a) is not type(b) or a != b:
        diffs.append(f"{path}: {a!r} != {b!r}")
    return (not diffs), diffs


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crosscheck_v3_bin50() -> dict:
    """Re-aggregate the six archived v3 bin50 cells and compare bitwise with
    results/magi_hg/m6_1a_horizon_v3_gate_a2.json.  Any mismatch aborts."""
    v3gate.load_protocol()  # verify frozen v3 protocol bytes too
    gate_path = contract.ROOT / v3gate.RESULTS_PATH
    _require(gate_path.exists(), f"missing archived v3 gate {v3gate.RESULTS_PATH}")
    archived = json.loads(gate_path.read_text())

    fresh_dir = contract.ROOT / v3gate.OUT_DIR
    arch_dir = contract.ROOT / v3gate.ARCHIVE_DIR
    fresh_rows = []
    cell_files = {}
    for truth in ("plds", "glm"):
        for seed in SEEDS:
            p = fresh_dir / f"a2_{truth}_s{seed}.json"
            _require(p.exists(), f"missing archived v3 bin50 cell {p}")
            cell = json.loads(p.read_text())
            _require(cell.get("protocol_sha256") == v3gate.PROTOCOL_SHA256,
                     f"v3 cell {p} protocol_sha256 mismatch")
            _require(cell.get("truth") == truth and cell.get("seed") == seed,
                     f"v3 cell {p} identity mismatch")
            fresh_rows.append(cell)
            cell_files[str(p.relative_to(contract.ROOT))] = _sha256_file(p)

    arch_rows = []
    for truth in ("plds", "glm"):
        for seed in SEEDS:
            p = arch_dir / f"a2_{truth}_s{seed}.json"
            _require(p.exists(), f"missing archived v2 cell {p}")
            arch_rows.append(json.loads(p.read_text()))

    v3_verdicts = v3gate._verdicts_from_cells(fresh_rows)
    arch_verdicts = v3gate._verdicts_from_cells(arch_rows)
    fresh_overall = bool(v3_verdicts.get("plds", {}).get("pass") and
                         v3_verdicts.get("glm", {}).get("pass") and
                         len(v3_verdicts) == 2)
    arch_overall = bool(arch_verdicts.get("plds", {}).get("pass") and
                        arch_verdicts.get("glm", {}).get("pass") and
                        len(arch_verdicts) == 2)
    xcheck = {}
    for truth in ("plds", "glm"):
        dev = {}
        for seed in SEEDS:
            fr = next(r for r in fresh_rows if r["truth"] == truth and r["seed"] == seed)
            ar = next(r for r in arch_rows if r["truth"] == truth and r["seed"] == seed)
            for ep in ("H3_minus_H1", "H3_minus_H4"):
                dev[f"{seed}_{ep}"] = float(fr["scored"]["endpoints_1s"][ep]
                                            - ar["scored"]["endpoints_1s"][ep])
        xcheck[truth] = {"fresh_minus_archived": dev,
                         "max_abs_diff": float(max(abs(v) for v in dev.values()))}

    recomputed = {
        "schema": "magi_hg.m6_1a.gate_a2.v3",
        "protocol_sha256": v3gate.PROTOCOL_SHA256,
        "n_seeds": len(SEEDS),
        "verdicts_v3_fresh": v3_verdicts,
        "crosscheck_archived_v2": arch_verdicts,
        "fresh_vs_archived_crosscheck": xcheck,
        "gate_pass": fresh_overall,
        "crosscheck_gate_pass": arch_overall,
        "crosscheck_verdicts_agree": bool(fresh_overall == arch_overall),
    }
    fields = list(recomputed.keys())
    comparison = {}
    diffs = []
    for field in fields:
        ok, d = _bitwise_equal(recomputed[field], archived.get(field), field)
        comparison[field] = bool(ok)
        if not ok:
            diffs.extend(d)
    bitwise_exact = bool(all(comparison.values()) and not diffs)
    evidence = {
        "status": "PASS" if bitwise_exact else "FAIL",
        "v3_protocol_sha256": v3gate.PROTOCOL_SHA256,
        "v3_protocol_reverified": True,
        "archived_gate_path": str(v3gate.RESULTS_PATH),
        "archived_gate_sha256": _sha256_file(gate_path),
        "archived_v3_cell_sha256": cell_files,
        "n_archived_v3_cells": len(fresh_rows),
        "n_archived_v2_cells": len(arch_rows),
        "fields_compared": fields,
        "field_bitwise_equal": comparison,
        "recomputed_verdicts_v3_fresh": v3_verdicts,
        "recomputed_gate_pass": fresh_overall,
        "bitwise_exact": bitwise_exact,
        "diffs": diffs,
    }
    if not bitwise_exact:
        raise ValueError("v3 bin50 crosscheck FAILED: " + "; ".join(diffs[:10]))
    return evidence


def aggregate() -> dict:
    load_protocol()
    d = contract.ROOT / OUT_DIR
    rows = []
    for truth in ("plds", "glm"):
        for seed in SEEDS:
            p = d / f"a2_{truth}_s{seed}.json"
            _require(p.exists(), f"missing bin250 cell {p}")
            cell = json.loads(p.read_text())
            _require(cell.get("protocol_sha256") == PROTOCOL_SHA256,
                     f"bin250 cell {p} protocol_sha256 mismatch")
            _require(cell.get("truth") == truth and cell.get("seed") == seed,
                     f"bin250 cell {p} identity mismatch")
            rows.append(cell)

    xcheck = crosscheck_v3_bin50()
    verdicts = _verdicts_from_cells(rows)
    _require("plds" in verdicts and "glm" in verdicts, "incomplete verdicts")
    plds_pass = bool(verdicts["plds"]["pass"])
    glm_pass = bool(verdicts["glm"]["pass"])
    if plds_pass and glm_pass:
        branch = "plds_pass_and_glm_pass"
    elif plds_pass and not glm_pass:
        branch = "plds_pass_and_glm_fail"
    else:
        branch = "plds_fail"

    doc = {
        "schema": "magi_hg.m6_1a.bin250_a2.gate.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "geometry": {
            "bin_ms": 250, "dt": DT, "t_fit_bins": T_FIT, "t_eval_bins": T_EVAL,
            "history_lags": LAGS, "horizon_bins": H, "horizon_max_s": H * DT,
            "latent_k": K, "n_units": N_UNITS, "seeds": list(SEEDS),
            "n_origins": N_ORIGINS, "origin_spacing_bins": ORIGIN_SPACING,
            "origin_spacing_s": ORIGIN_SPACING_S,
            "one_second_endpoint_bins": int(round(1.0 / DT)),
            "mc_draws": MC_DRAWS, "n_grid": N_GRID, "ceiling": CEILING,
        },
        "n_seeds": len(SEEDS),
        "reparameterizations": [
            {
                "component": "simulate_glm_panel",
                "v3_behavior": "Xhist allocated (N_UNITS, LAGS) and shifted with np.vstack([Y[t][None,:], Xhist[:-1]]); runs only because v3 had N_UNITS==LAGS==20 (rows=time, cols=unit coupling).",
                "bin250_rewrite": "Xhist kept (N_UNITS, LAGS) and shifted along the lag axis; eta_i = a_i + sum_l W[i,l]*log1p(y_i(t-1-l)), matching _glm_truth per-unit kernel layout.",
            },
            {
                "component": "origin_grid",
                "v3_behavior": "N_ORIGINS=24, ORIGIN_SPACING=40 bins = 2.0 s at 50 ms",
                "bin250_rewrite": "N_ORIGINS=24, ORIGIN_SPACING=8 bins = 2.0 s at 250 ms (same 0..48 s coverage of 70 s eval split)",
            },
            {
                "component": "one_second_endpoint",
                "v3_behavior": "int(round(1/0.05)) = 20 horizon bins",
                "bin250_rewrite": "int(round(1/0.25)) = 4 horizon bins",
            },
        ],
        "verdicts": verdicts,
        "verdict_branch": branch,
        "verdict_logic": {
            "plds_pass_and_glm_pass": "J2=-0.1081 at 250ms admissible as cross-unit slow-latent evidence",
            "plds_pass_and_glm_fail": "same-family phantom as 50ms; -0.1081 inadmissible; latent-value verdict negative/undecided, co-smoothing upgrade required",
            "plds_fail": "instrument unfit at 250ms geometry itself; archived as-is",
        },
        "crosscheck_v3_bin50": xcheck,
        "note": ("250ms geometry mirror of frozen v3 A2 gate; all arms scored with the "
                 "verbatim v3 machinery and exact protocol-derived constants. Crosscheck "
                 "re-aggregates the six archived v3 bin50 cells and requires bitwise "
                 "equality with the archived v3 gate JSON."),
    }
    out_path = contract.ROOT / RESULTS_PATH
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    print("verified bin250_gate:", branch, "crosscheck:", xcheck["status"],
          "wrote", out_path)
    return doc


def main():
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "cell":
        worker_main(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "aggregate":
        aggregate()
    elif len(sys.argv) >= 2 and sys.argv[1] == "crosscheck":
        print(json.dumps(crosscheck_v3_bin50(), indent=1))
    else:
        print("usage: cell <seed> <plds|glm> | aggregate | crosscheck", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
