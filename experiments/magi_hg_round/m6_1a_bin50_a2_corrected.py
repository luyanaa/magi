"""M6-1A bin50 A2 corrected GLM-truth gate (simulator-correction rerun).

Sibling of frozen ``m6_1a_gate_a2_v3.py``.  Geometry constants are identical to
v3 bin50 (dt=0.05, T_FIT=2200, T_EVAL=1400, LAGS=20, H=40, K=4, N_UNITS=20,
N_ORIGINS=24, ORIGIN_SPACING=40, MC_DRAWS=256, N_GRID=200, CEILING=2e-4).

Sole change vs frozen v3: the GLM-truth panel generator ``simulate_glm_panel``
is imported verbatim from the bin250 sibling (``m6_1a_bin250_a2``), which
shifts Xhist along the lag axis instead of the v3 unit-axis ``np.vstack`` bug.
Everything else is called verbatim from frozen modules:

  * ``_glm_truth``                         -> m6_1a_gate_a2_v3 (LAGS=20, DT=0.05)
  * ``gate_score_panel_v3``                -> m6_1a_gate_a2_v3 (v3 globals match)
  * ``_verdicts_from_cells``               -> m6_1a_gate_a2_v3
  * EWMA/direct-multistep/H5N              -> m6_1a_machinery_v3 (via v3gate)
  * PLDS filter / predictive MC PMF        -> m6_plds / m6_count_lds_v3 (via v3gate)

Protocol ``results/magi_hg/m6_1a_bin50_a2_corrected_protocol.json`` is pinned
by SHA-256 and verified before every cell/aggregate execution.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import m6_plds
from . import m6_1a_gate_a2_v3 as v3gate
from . import m6_1a_bin250_a2 as bin250

PROTOCOL_PATH = "results/magi_hg/m6_1a_bin50_a2_corrected_protocol.json"
PROTOCOL_SHA256 = "1d60d997c34b823a686df7f60377824c9f6d8a966ccdde32511b95475f417974"
OUT_DIR = Path("results/magi_hg/m6_1a_bin50_a2_corrected_cells")
RESULTS_PATH = Path("results/magi_hg/m6_1a_bin50_a2_corrected_gate.json")

# v3 bin50 geometry, verbatim (asserted against frozen v3gate at import).
K = 4
N_UNITS = 20
T_FIT = 2200
T_EVAL = 1400
DT = 0.05
LAGS = 20
H = 40  # 2 s at 50 ms
N_ORIGINS = 24
ORIGIN_SPACING = 40
MC_DRAWS = 256
N_GRID = 200
CEILING = 2e-4
SEEDS = (101, 202, 303)

# Sole reparameterization: corrected GLM panel generator from bin250 sibling.
simulate_glm_panel = bin250.simulate_glm_panel

_GEOMETRY_EQUAL_V3 = (
    K == v3gate.K
    and N_UNITS == v3gate.N_UNITS
    and T_FIT == v3gate.T_FIT
    and T_EVAL == v3gate.T_EVAL
    and DT == v3gate.DT
    and LAGS == v3gate.LAGS
    and H == v3gate.H
    and N_ORIGINS == v3gate.N_ORIGINS
    and ORIGIN_SPACING == v3gate.ORIGIN_SPACING
    and MC_DRAWS == v3gate.MC_DRAWS
    and N_GRID == v3gate.N_GRID
    and CEILING == v3gate.CEILING
    and SEEDS == v3gate.SEEDS
)
if not _GEOMETRY_EQUAL_V3:
    raise ValueError("bin50 geometry constants drifted from frozen v3")


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    _require(tuple(proto["grid"]["glm_truth_seeds"]) == SEEDS, "protocol glm seeds mismatch")
    _require(float(proto["criteria"]["ceiling_nats_per_bin"]) == CEILING, "protocol ceiling mismatch")
    _require(proto["grid"].get("plds_truth_rerun") is False, "protocol scope mismatch: PLDS")
    _require(proto["grid"].get("bin250_rerun") is False, "protocol scope mismatch: bin250")
    return proto


def run_cell(seed: int) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    truth = v3gate._glm_truth(rng)
    Y = simulate_glm_panel(truth, T_FIT + T_EVAL, DT, rng)
    Y = np.asarray(Y, dtype=np.int64)
    Yfit, Yev = Y[:T_FIT], Y[T_FIT:]

    emcfg = {"max_iterations": 50, "rel_tol": 1e-5}
    res = m6_plds.fit_plds(Yfit.astype(np.float64), K, DT, 'poisson', emcfg,
                           np.random.default_rng(seed + 13))
    params = res["params"]
    scored = v3gate.gate_score_panel_v3(Yfit, Yev, params, seedbase=seed * 1000 + 17)
    return {"seed": seed, "truth": "glm", "scored": scored,
            "protocol_sha256": PROTOCOL_SHA256,
            "em_iterations": int(res.get("em_iterations", -1)),
            "seconds": round(time.time() - t0, 1)}


def worker_main(seed: int, truth_kind: str):
    load_protocol()  # refuse to execute unless protocol bytes match the pin
    _require(truth_kind == "glm", f"only glm rerun is frozen, got {truth_kind}")
    _require(seed in SEEDS, f"seed {seed} not in frozen grid {SEEDS}")
    out = run_cell(seed)
    d = contract.ROOT / OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"a2_{truth_kind}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[a2-bin50-corrected] {truth_kind} seed {seed} done in {out['seconds']}s", flush=True)


def _endpoints_of(cell: dict) -> dict:
    return cell["scored"]["endpoints_1s"]


def aggregate() -> dict:
    proto = load_protocol()
    d = contract.ROOT / OUT_DIR
    rows = []
    cell_shas = {}
    for seed in SEEDS:
        p = d / f"a2_glm_s{seed}.json"
        _require(p.exists(), f"missing corrected bin50 cell {p}")
        cell = json.loads(p.read_text())
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256,
                 f"corrected cell {p} protocol_sha256 mismatch")
        _require(cell.get("truth") == "glm" and cell.get("seed") == seed,
                 f"corrected cell {p} identity mismatch")
        rows.append(cell)
        cell_shas[str(p.relative_to(contract.ROOT))] = _sha256_file(p)

    verdicts = v3gate._verdicts_from_cells(rows)
    _require(set(verdicts.keys()) == {"glm"}, f"unexpected verdict keys {sorted(verdicts)}")
    glm_pass = bool(verdicts["glm"]["pass"])

    # Comparison artifact 1: archived (bug-corrupted) v3 bin50 gate JSON.
    v3_gate_path = contract.ROOT / v3gate.RESULTS_PATH
    _require(v3_gate_path.exists(), "missing archived v3 gate")
    v3_gate = json.loads(v3_gate_path.read_text())
    v3_glm = v3_gate["verdicts_v3_fresh"]["glm"]

    # Comparison artifact 2: bin250 adjudicated gate JSON (correct generator, other geometry).
    bin250_gate_path = contract.ROOT / bin250.RESULTS_PATH
    _require(bin250_gate_path.exists(), "missing bin250 gate")
    bin250_gate = json.loads(bin250_gate_path.read_text())
    b250_glm = bin250_gate["verdicts"]["glm"]

    per_seed = {}
    cols = ("H3_minus_H4", "H4_minus_H1", "H3_minus_H1", "H5N_minus_H3")
    for seed in SEEDS:
        row = next(r for r in rows if r["seed"] == seed)
        corr = _endpoints_of(row)
        arch = v3_glm["per_seed_endpoints"][str(seed)]
        b250 = b250_glm["per_seed_endpoints"][str(seed)]
        per_seed[str(seed)] = {
            "bin50_corrected": {k: float(corr[k]) for k in cols},
            "bin50_archived_v3_buggy": {k: float(arch[k]) for k in cols},
            "bin250_correct": {k: float(b250[k]) for k in cols},
            "delta_corrected_minus_archived": {
                k: float(corr[k] - arch[k]) for k in cols
            },
            "mean_nll_1s_bin50_corrected": row["scored"]["mean_nll_1s"],
            "em_iterations": row["em_iterations"],
            "seconds": row["seconds"],
        }

    def _median_of(field, source_key):
        vals = []
        for seed in SEEDS:
            src = per_seed[str(seed)][source_key]
            vals.append(float(src[field]))
        return float(np.median(vals))

    medians = {}
    for field in cols:
        medians[field] = {
            "bin50_corrected": _median_of(field, "bin50_corrected"),
            "bin50_archived_v3_buggy": _median_of(field, "bin50_archived_v3_buggy"),
            "bin250_correct": _median_of(field, "bin250_correct"),
        }

    b250_glm_pass = bool(b250_glm["pass"])
    cross_geometry = {
        "bin50_corrected_glm_pass": glm_pass,
        "bin250_glm_pass": b250_glm_pass,
        "same_type": bool(glm_pass == b250_glm_pass),
        "relationship": (
            "both PASS: consistent simulation attribution across geometries"
            if glm_pass and b250_glm_pass else
            "both FAIL: consistent GLM-truth phantom across geometries"
            if (not glm_pass and not b250_glm_pass) else
            "divergent: bin50-corrected=%s vs bin250=%s"
            % ("PASS" if glm_pass else "FAIL", "PASS" if b250_glm_pass else "FAIL")
        ),
    }

    recurrence_doc = {
        "component": "simulate_glm_panel",
        "v3_behavior": (
            "Xhist allocated (N_UNITS, LAGS) and shifted along rows with "
            "np.vstack([Y[t][None,:], Xhist[:-1]]); runs only because v3 had "
            "N_UNITS==LAGS==20, mixing unit and lag axes."
        ),
        "bin50_corrected": (
            "imported verbatim from m6_1a_bin250_a2.simulate_glm_panel: Xhist kept "
            "(N_UNITS, LAGS) and shifted along lag axis; eta_i = a_i + sum_l "
            "W[i,l]*log1p(y_i(t-1-l)), matching _glm_truth per-unit kernel layout."
        ),
    }

    doc = {
        "schema": "magi_hg.m6_1a.bin50_a2_corrected.gate.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "geometry": {
            "bin_ms": 50, "dt": DT, "t_fit_bins": T_FIT, "t_eval_bins": T_EVAL,
            "history_lags": LAGS, "horizon_bins": H, "horizon_max_s": H * DT,
            "latent_k": K, "n_units": N_UNITS, "seeds": list(SEEDS),
            "n_origins": N_ORIGINS, "origin_spacing_bins": ORIGIN_SPACING,
            "origin_spacing_s": ORIGIN_SPACING * DT,
            "one_second_endpoint_bins": int(round(1.0 / DT)),
            "mc_draws": MC_DRAWS, "n_grid": N_GRID, "ceiling": CEILING,
        },
        "n_seeds": len(SEEDS),
        "reparameterizations": [recurrence_doc],
        "machinery_reuse": {
            "glm_truth": "v3gate._glm_truth (frozen m6_1a_gate_a2_v3)",
            "simulate_glm_panel": "bin250.simulate_glm_panel (m6_1a_bin250_a2, sole generator fix)",
            "gate_score_panel_v3": "v3gate.gate_score_panel_v3 (frozen m6_1a_gate_a2_v3)",
            "verdict_fn": "v3gate._verdicts_from_cells (frozen m6_1a_gate_a2_v3)",
            "module_sha256": {
                "m6_1a_gate_a2_v3.py": _sha256_file(contract.ROOT / "experiments/magi_hg_round/m6_1a_gate_a2_v3.py"),
                "m6_1a_bin250_a2.py": _sha256_file(contract.ROOT / "experiments/magi_hg_round/m6_1a_bin250_a2.py"),
                "m6_1a_machinery_v3.py": _sha256_file(contract.ROOT / "experiments/magi_hg_round/m6_1a_machinery_v3.py"),
                "m6_count_lds_v3.py": _sha256_file(contract.ROOT / "experiments/magi_hg_round/m6_count_lds_v3.py"),
                "m6_plds.py": _sha256_file(contract.ROOT / "experiments/magi_hg_round/m6_plds.py"),
                "m6_1a_bin50_a2_corrected.py": _sha256_file(contract.ROOT / "experiments/magi_hg_round/m6_1a_bin50_a2_corrected.py"),
            },
            "geometry_constants_equal_v3gate": True,
        },
        "verdicts": verdicts,
        "glm_verdict": "PASS" if glm_pass else "FAIL",
        "per_seed": per_seed,
        "medians": medians,
        "archived_v3_comparison": {
            "source_path": str(v3gate.RESULTS_PATH),
            "source_sha256": _sha256_file(v3_gate_path),
            "archived_glm_verdict": "PASS" if bool(v3_glm["pass"]) else "FAIL",
            "archived_glm_H3_minus_H4_median": float(v3_glm["H3_minus_H4_median"]),
        },
        "bin250_comparison": {
            "source_path": str(bin250.RESULTS_PATH),
            "source_sha256": _sha256_file(bin250_gate_path),
            "bin250_glm_verdict": "PASS" if b250_glm_pass else "FAIL",
            "bin250_glm_H3_minus_H4_median": float(b250_glm["H3_minus_H4_median"]),
        },
        "cross_geometry_consistency": cross_geometry,
        "corrected_cell_sha256": cell_shas,
        "note": (
            "Frozen-protocol correction rerun of bin50 GLM-truth only (seeds 101/202/303). "
            "v3 bin50 geometry constants unchanged; only simulate_glm_panel replaced by the "
            "bin250 sibling's lag-axis implementation. Scoring machinery and criteria are "
            "called verbatim from frozen m6_1a_gate_a2_v3. PLDS-truth not rerun; bin250 not "
            "rerun; real data not rerun. scored=false, promotion=none."
        ),
    }
    out_path = contract.ROOT / RESULTS_PATH
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    print("bin50 corrected GLM verdict:", doc["glm_verdict"],
          "median H3-H4:", medians["H3_minus_H4"]["bin50_corrected"],
          "same_type_with_bin250:", cross_geometry["same_type"],
          "wrote", out_path)
    return doc


def main():
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "cell":
        worker_main(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "aggregate":
        aggregate()
    else:
        print("usage: cell <seed> <glm> | aggregate", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
