"""M8-RW-PLDS 2-cell identifiability simulation per frozen protocol
results/magi_hg/m8_rwplds_ident_protocol.json (SHA pinned below).

Scalar latent AR(1) generator with Poisson observations, two fitter arms
(F-CAP = frozen default spectral cap 0.995; F-FREE = no cap), endpoint
extraction for identifiability readouts (E-SEP/E-ATT/E-QCOLLAPSE/E-TRACK/
E-LEVEL/E-STATIC/E-N/E-T).

CLI:
  python -m experiments.magi_hg_round.m8_rwplds_ident_sim grid       # list cells
  python -m experiments.magi_hg_round.m8_rwplds_ident_sim run <idx>  # run one cell
  python -m experiments.magi_hg_round.m8_rwplds_ident_sim aggregate
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds

PROTOCOL_PATH = "results/magi_hg/m8_rwplds_ident_protocol.json"
PROTOCOL_SHA256 = "7ef5bb13bf34d239eb89c51c898280452bfd5e079206587e8959fa2c96e02c9a"
CELL_DIR = "results/magi_hg/m8_rwplds_ident_cells"
SCORE_PATH = "results/magi_hg/m8_rwplds_ident_score.json"
AGENT_SIZE = 80  # cells per worker chunk

DT = 0.25


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_protocol():
    sha = _sha_file(contract.ROOT / PROTOCOL_PATH)
    if sha != PROTOCOL_SHA256:
        raise ValueError(f"protocol sha mismatch: {sha} != {PROTOCOL_SHA256}")
    return sha


def _seed_stream(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % (2 ** 31)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# cell grid construction
# ---------------------------------------------------------------------------

def build_cells() -> list[dict]:
    cells = []
    # main grid (n=2, T=440)
    a_list = [0.8, 0.95, 0.98, 0.995, 1.0]
    q_list = [0.005, 0.02, 0.08]
    for a in a_list:
        for q in q_list:
            for cm in (0.3, 0.8):
                for sign in ("same", "oppo"):
                    for mu in (0.7, 3.0):
                        for seed in (11, 22, 33, 44, 55):
                            cells.append({"grid": "main", "n": 2, "T": 440,
                                          "a": a, "q": q, "c_mag": cm,
                                          "sign": sign, "mu_bar": mu,
                                          "seed": seed})
    # static arm
    for cm in (0.3, 0.8):
        for sign in ("same", "oppo"):
            for mu in (0.7, 3.0):
                for seed in (11, 22, 33, 44, 55):
                    cells.append({"grid": "main", "n": 2, "T": 440,
                                  "a": None, "q": 0.0, "c_mag": cm,
                                  "sign": sign, "mu_bar": mu, "seed": seed,
                                  "static": True})
    # sensitivity subset
    sens = {"a": [0.98, 1.0], "q": [0.02], "c_mag": [0.8],
            "sign": ["same", "oppo"], "mu_bar": [0.7, 3.0],
            "seed": [11, 22, 33, 44, 55]}
    for n in (8, 32):
        for a in sens["a"]:
            for q in sens["q"]:
                for cm in sens["c_mag"]:
                    for sign in sens["sign"]:
                        for mu in sens["mu_bar"]:
                            for seed in sens["seed"]:
                                cells.append({"grid": "sens_n", "n": n, "T": 440,
                                              "a": a, "q": q, "c_mag": cm,
                                              "sign": sign, "mu_bar": mu,
                                              "seed": seed})
    for T in (1760,):
        for a in sens["a"]:
            for q in sens["q"]:
                for cm in sens["c_mag"]:
                    for sign in sens["sign"]:
                        for mu in sens["mu_bar"]:
                            for seed in sens["seed"]:
                                cells.append({"grid": "sens_T", "n": 2, "T": T,
                                              "a": a, "q": q, "c_mag": cm,
                                              "sign": sign, "mu_bar": mu,
                                              "seed": seed})
    # tag every cell with a stable key
    for c in cells:
        c["cell_key"] = _cell_key(c)
    return cells


def _cell_key(c: dict) -> str:
    parts = [c["grid"], c["n"], c["T"], c["a"] if c["a"] is not None else "static",
             c["q"], c["c_mag"], c["sign"], c["mu_bar"], c["seed"]]
    return "_".join(str(p) for p in parts)


def fit_seed_for(key: str) -> int:
    return _seed_stream("fit", key)


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

def generate(c: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Y, z_true, b) for cell spec c. Y (T,n) int."""
    rng = np.random.default_rng(_seed_stream("gen", c["cell_key"]))
    T = int(c["T"])
    n = int(c["n"])
    cm = float(c["c_mag"])
    if c.get("static"):
        z = np.full(T, 1.0)
    else:
        a = float(c["a"])
        q = float(c["q"])
        z = np.zeros(T)
        eps = rng.normal(0.0, np.sqrt(q), T)
        for t in range(1, T):
            z[t] = a * z[t - 1] + eps[t]
    if c["sign"] == "same":
        cvec = np.full(n, cm)
    else:
        cvec = np.array([cm if i % 2 == 0 else -cm for i in range(n)])
    b = np.full(n, np.log(float(c["mu_bar"]) / n / DT))
    lam = DT * np.exp(np.outer(z, cvec) + b[None, :])
    Y = rng.poisson(lam).astype(np.float64)
    return Y, z, b


# ---------------------------------------------------------------------------
# one fit arm
# ---------------------------------------------------------------------------

def fit_arm(Y, z_true, c: dict, arm: str) -> dict:
    if arm == "F-CAP":
        cfg = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
        cap = 0.995
    elif arm == "F-FREE":
        cfg = {"max_iterations": 300, "rel_tol": 1e-5, "spectral_cap": 0.0}
        cap = None
    else:
        raise ValueError(arm)
    seed = fit_seed_for(c["cell_key"] + "_" + arm)
    t0 = time.time()
    fit = m6_plds.fit_plds(Y, 1, DT, "poisson", cfg, np.random.default_rng(seed))
    wall = time.time() - t0
    a_hat = float(fit.params["A"][0, 0])
    q_hat = float(fit.params["Q"][0, 0])
    zh = np.asarray(fit.z_mean).reshape(-1)
    zc = z_true - z_true.mean()
    zhc = zh - zh.mean()
    if zc.std() < 1e-12:
        corr = None
        level_indeterminate = True
    else:
        corr = float(np.corrcoef(zc, zhc)[0, 1])
        level_indeterminate = False
    level_err = float((zh - z_true).mean())
    finite = bool(np.isfinite([a_hat, q_hat, fit.fit_loglik_laplace]).all()
                  and (corr is None or np.isfinite(corr)))
    return {
        "arm": arm,
        "fit_seed": int(seed),
        "a_hat": a_hat,
        "q_hat": q_hat,
        "hit_cap": bool(cap is not None and abs(a_hat - cap) < 1e-9),
        "converged": bool(fit.converged),
        "em_iterations": int(fit.em_iterations),
        "fit_loglik_laplace": float(fit.fit_loglik_laplace),
        "track_corr_signed": corr,
        "track_corr_abs": None if corr is None else abs(corr),
        "level_err": level_err,
        "level_indeterminate": level_indeterminate,
        "z_hat_std": float(zh.std()),
        "finite": finite,
        "walltime_s": round(wall, 2),
    }


def run_cell(idx: int) -> dict:
    verify_protocol()
    cells = build_cells()
    if idx < 0 or idx >= len(cells):
        raise SystemExit(f"cell idx out of range 0..{len(cells)-1}")
    c = cells[idx]
    out_path = contract.ROOT / CELL_DIR / f"{c['cell_key']}.json"
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("protocol_sha256") == PROTOCOL_SHA256:
            return old
    Y, z_true, b = generate(c)
    data_sha = hashlib.sha256(Y.astype(np.int64).tobytes()).hexdigest()
    arms = {}
    for arm in ("F-CAP", "F-FREE"):
        arms[arm] = fit_arm(Y, z_true, c, arm)
    out = {
        "schema": "magi_hg.m8_rwplds_ident.cell.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "cell": c,
        "data_sha256": data_sha,
        "counts_summary": {"mean_per_bin": float(Y.mean()),
                           "max": float(Y.max())},
        "arms": arms,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    tmp.replace(out_path)
    return out


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Mann-Whitney ROC AUC for pos > neg."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    # handle ties by average ranks
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _median(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def aggregate() -> dict:
    verify_protocol()
    cells = build_cells()
    rows = []
    missing = []
    for c in cells:
        p = contract.ROOT / CELL_DIR / f"{c['cell_key']}.json"
        if not p.exists():
            missing.append(c["cell_key"])
            continue
        rows.append(json.loads(p.read_text()))
    print(f"[aggregate] loaded {len(rows)}/{len(cells)} cells, missing {len(missing)}")

    def base_key(r):
        c = r["cell"]
        return (c["grid"], c["n"], c["T"],
                c["a"] if c["a"] is not None else "static",
                c["q"], c["c_mag"], c["sign"], c["mu_bar"])

    # per-cell aggregated table
    grouped: dict[tuple, list] = {}
    for r in rows:
        grouped.setdefault(base_key(r), []).append(r)

    table = []
    for key, rs in grouped.items():
        entry = {"grid": key[0], "n": key[1], "T": key[2], "a": key[3],
                 "q": key[4], "c_mag": key[5], "sign": key[6], "mu_bar": key[7],
                 "n_seeds": len(rs), "arms": {}}
        for arm in ("F-CAP", "F-FREE"):
            aa = [r["arms"][arm] for r in rs]
            a_hats = [x["a_hat"] for x in aa]
            q_hats = [x["q_hat"] for x in aa]
            q_true = float(key[4])
            qcollapse = None
            if q_true > 0:
                qcollapse = float(np.mean([qh / q_true < 0.1 for qh in q_hats]))
            entry["arms"][arm] = {
                "a_hat_median": _median(a_hats),
                "a_hat_min": float(min(a_hats)), "a_hat_max": float(max(a_hats)),
                "q_hat_median": _median(q_hats),
                "q_hat_ratio_median": (_median(q_hats) / q_true) if q_true > 0 else None,
                "q_collapse_frac": qcollapse,
                "converged_frac": float(np.mean([x["converged"] for x in aa])),
                "hit_cap_frac": float(np.mean([x["hit_cap"] for x in aa])),
                "em_iter_median": _median([x["em_iterations"] for x in aa]),
                "track_corr_abs_median": _median([x["track_corr_abs"] for x in aa]),
                "track_corr_signed_median": _median([x["track_corr_signed"] for x in aa]),
                "level_err_std_across_seeds": float(np.std([x["level_err"] for x in aa])),
                "z_hat_std_median": _median([x["z_hat_std"] for x in aa]),
                "all_finite": bool(all(x["finite"] for x in aa)),
            }
        table.append(entry)

    # E-SEP: ROC AUC separating a_true=1.0 from a_true=X, within each
    # (n,T,|c|,sign,mu,q,arm) cell across the 5 seeds
    sep = []
    by_cond = {}
    for r in rows:
        c = r["cell"]
        if c.get("static"):
            continue
        cond = (c["n"], c["T"], c["c_mag"], c["sign"], c["mu_bar"], c["q"])
        by_cond.setdefault(cond, {}).setdefault(c["a"], []).append(r)
    for cond, bya in sorted(by_cond.items(), key=lambda t: str(t[0])):
        for ref_a in (0.995, 0.98, 0.95, 0.8):
            if 1.0 not in bya or ref_a not in bya:
                continue
            for arm in ("F-CAP", "F-FREE"):
                pos = np.array([r["arms"][arm]["a_hat"] for r in bya[1.0]])
                neg = np.array([r["arms"][arm]["a_hat"] for r in bya[ref_a]])
                auc = roc_auc(pos, neg)
                sep.append({"n": cond[0], "T": cond[1], "c_mag": cond[2],
                            "sign": cond[3], "mu_bar": cond[4], "q": cond[5],
                            "compare": f"RW_vs_{ref_a}", "arm": arm,
                            "auc": auc,
                            "pos_median": float(np.median(pos)),
                            "neg_median": float(np.median(neg))})

    # E-ATT summary: median a_hat per (a_true, arm) across main grid
    att = []
    for a_val in sorted(set(r["cell"]["a"] for r in rows
                            if r["cell"]["grid"] == "main" and not r["cell"].get("static")),
                        key=lambda x: 0 if x is None else x):
        for arm in ("F-CAP", "F-FREE"):
            vals = [r["arms"][arm]["a_hat"] for r in rows
                    if r["cell"]["grid"] == "main"
                    and not r["cell"].get("static")
                    and r["cell"]["a"] == a_val]
            if vals:
                att.append({"a_true": a_val, "arm": arm, "n_cells": len(vals),
                            "a_hat_median": float(np.median(vals)),
                            "a_hat_p10": float(np.percentile(vals, 10)),
                            "a_hat_p90": float(np.percentile(vals, 90)),
                            "bias_median": float(np.median(vals) - a_val)})

    out = {
        "schema": "magi_hg.m8_rwplds_ident.score.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": verify_protocol(),
        "created_utc": _now(),
        "scored": False, "promotion": "none",
        "n_cells_total": len(cells), "n_cells_loaded": len(rows),
        "missing_cells": missing[:20],
        "table": table,
        "e_sep": sep,
        "e_att": att,
    }
    contract.ROOT.joinpath(SCORE_PATH).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("[aggregate] wrote", SCORE_PATH)
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "grid":
        cells = build_cells()
        print(len(cells))
        for i, c in enumerate(cells[:5]):
            print(i, c["cell_key"])
        return
    if cmd == "run":
        rs = run_cell(int(sys.argv[2]))
        c = rs["cell"]
        print(f"done {c['cell_key']} cap a={rs['arms']['F-CAP']['a_hat']:.4f} "
              f"free a={rs['arms']['F-FREE']['a_hat']:.4f}", flush=True)
        return
    if cmd == "run-chunk":
        # run indices [start, end)
        start, end = int(sys.argv[2]), int(sys.argv[3])
        t0 = time.time()
        for i in range(start, end):
            run_cell(i)
            if (i - start) % 10 == 0:
                print(f"[chunk {start}:{end}] {i} elapsed {time.time()-t0:.0f}s", flush=True)
        print(f"[chunk {start}:{end}] complete in {time.time()-t0:.0f}s", flush=True)
        return
    if cmd == "aggregate":
        aggregate()
        return
    raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
