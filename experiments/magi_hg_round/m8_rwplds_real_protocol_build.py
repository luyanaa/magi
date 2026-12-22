"""Build the frozen protocol for M8-RW-PLDS real-data strong-unit usability
validation (results/magi_hg/m8_rwplds_real_protocol.json).

Run once BEFORE any fit cell is executed:
  PYTHONPATH="$PWD" .venv/bin/python -u experiments/magi_hg_round/m8_rwplds_real_protocol_build.py
The printed SHA-256 is pinned in experiments/magi_hg_round/m8_rwplds_real.py
and in docs/MAGI_HG_M8_RWPLDS_REAL_DESIGN.zh-CN.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_1a_horizon_v3 as hv3

OUT_PATH = contract.ROOT / "results/magi_hg/m8_rwplds_real_protocol.json"
DESIGN_DOC = "docs/MAGI_HG_M8_RWPLDS_REAL_DESIGN.zh-CN.md"
COHORT = ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"]
W_THRESHOLD = 1.0
SEEDS = [0, 1, 2]
DT_BIN250 = 0.25
DT_BIN50 = 0.05


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _seed_stream(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % (2 ** 31)


def main() -> dict:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data_bin250 = {}
    data_bin50 = {}
    strong = {}
    for a in COHORT:
        meta_path = contract.ROOT / f"artifacts/magi_hg/m6_1a/bin250/{a}_m61a_fitmeta.json"
        meta_sha = _sha_file(meta_path)
        meta = json.loads(meta_path.read_text())
        fit_path = contract.ROOT / meta["plds_fit_path"]
        fit_sha = _sha_file(fit_path)
        assert fit_sha == meta["plds_fit_sha256"], f"fitmeta sha mismatch {a}"
        npz = np.load(fit_path)
        C = np.asarray(npz["C"], dtype=np.float64)
        mu0 = np.asarray(npz["mu0"], dtype=np.float64)
        V0 = np.asarray(npz["V0"], dtype=np.float64)
        A = np.asarray(npz["A"], dtype=np.float64)

        d250 = contract.ROOT / hv3.panel_dir(a, "bin250")
        fit250_path = d250 / f"{a}_fit_counts.npy"
        eval250_path = d250 / f"{a}_eval_counts.npy"
        fit250 = np.load(fit250_path).astype(np.int64)
        eval250 = np.load(eval250_path).astype(np.int64)

        d50 = contract.ROOT / hv3.panel_dir(a, "bin50")
        fit50_path = d50 / f"{a}_fit_counts.npy"
        eval50_path = d50 / f"{a}_eval_counts.npy"
        fit50 = np.load(fit50_path).astype(np.int64)
        eval50 = np.load(eval50_path).astype(np.int64)

        n_units = int(fit250.shape[1])
        assert fit250.shape == (440, n_units) and eval250.shape == (280, n_units)
        assert fit50.shape == (2200, n_units) and eval50.shape == (1400, n_units)
        assert C.shape == (n_units, 4), f"C shape {C.shape} {a}"
        # bin250 = consecutive 5-bin block sums of bin50 (panel consistency)
        assert np.array_equal(fit50.reshape(440, 5, n_units).sum(axis=1), fit250), f"fit50->250 mismatch {a}"
        assert np.array_equal(eval50.reshape(280, 5, n_units).sum(axis=1), eval250), f"eval50->250 mismatch {a}"

        data_bin250[a] = {
            "fitmeta_path": str(meta_path.relative_to(contract.ROOT)),
            "fitmeta_sha256": meta_sha,
            "plds_fit_path": meta["plds_fit_path"],
            "plds_fit_sha256": fit_sha,
            "fit_counts_path": str(fit250_path.relative_to(contract.ROOT)),
            "fit_counts_sha256": _sha_file(fit250_path),
            "fit_counts_y_sha256": _sha_bytes(fit250.astype("<i8").tobytes()),
            "eval_counts_path": str(eval250_path.relative_to(contract.ROOT)),
            "eval_counts_sha256": _sha_file(eval250_path),
            "eval_counts_y_sha256": _sha_bytes(eval250.astype("<i8").tobytes()),
            "n_units": n_units,
            "fit_bins": 440,
            "eval_bins": 280,
            "fit_counts_sum": int(fit250.sum()),
            "eval_counts_sum": int(eval250.sum()),
        }
        data_bin50[a] = {
            "fit_counts_path": str(fit50_path.relative_to(contract.ROOT)),
            "fit_counts_sha256": _sha_file(fit50_path),
            "fit_counts_y_sha256": _sha_bytes(fit50.astype("<i8").tobytes()),
            "eval_counts_path": str(eval50_path.relative_to(contract.ROOT)),
            "eval_counts_sha256": _sha_file(eval50_path),
            "eval_counts_y_sha256": _sha_bytes(eval50.astype("<i8").tobytes()),
            "n_units": n_units,
            "fit_bins": 2200,
            "eval_bins": 1400,
            "fit_counts_sum": int(fit50.sum()),
            "eval_counts_sum": int(eval50.sum()),
        }

        mu = fit250.mean(axis=0)
        loading_norm = np.linalg.norm(C, axis=1)
        w = (C ** 2).sum(axis=1) * mu
        sel = np.where(w >= W_THRESHOLD)[0]
        assert sel.size >= 2, f"subset too small {a}"
        # deterministic split: rank by (-w, unit_id); even ranks -> A, odd -> B
        order = sorted(sel.tolist(), key=lambda u: (-float(w[u]), int(u)))
        half_a = sorted(int(u) for k, u in enumerate(order) if k % 2 == 0)
        half_b = sorted(int(u) for k, u in enumerate(order) if k % 2 == 1)
        assert len(half_a) >= 2 and len(half_b) >= 2, f"split halves too small {a}"
        strong[a] = {
            "n_selected": int(sel.size),
            "units": [int(u) for u in sel],
            "w": [round(float(w[u]), 6) for u in sel],
            "loading_norm": [round(float(loading_norm[u]), 6) for u in sel],
            "mu_per_bin": [round(float(mu[u]), 6) for u in sel],
            "sum_w": round(float(w[sel].sum()), 6),
            "split_order_key": "rank by (-w, unit_id); even rank -> A, odd rank -> B",
            "split_unit": {"A": half_a, "B": half_b},
            "frozen_k4_context": {
                "spectral_radius_A": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 6),
                "abs_eigvals_A": [round(float(v), 6) for v in np.sort(np.abs(np.linalg.eigvals(A)))],
                "end_mean_std": round(float(np.std(npz["end_mean"])), 6) if "end_mean" in npz.files else None,
                "mu0_norm": round(float(np.linalg.norm(mu0)), 6),
                "V0_diag_mean": round(float(np.mean(np.diag(V0))), 6),
            },
        }

    ident_prot = "results/magi_hg/m8_rwplds_ident_protocol.json"
    ident_score = "results/magi_hg/m8_rwplds_ident_score.json"
    ident_results_doc = "docs/MAGI_HG_M8_RWPLDS_2CELL_IDENT_RESULTS.zh-CN.md"

    cells_counts = {
        "main": len(COHORT) * 2 * len(SEEDS),
        "split_unit": len(COHORT) * 2 * 2,
        "split_time": len(COHORT) * 2 * 2,
        "long_t": len(COHORT) * 2,
        "bin50": len(COHORT) * 2,
        "pred": len(COHORT) * 2,
    }

    proto = {
        "schema": "magi_hg.m8_rwplds_real.protocol.v1",
        "created_utc": now,
        "task": "M8-RW-PLDS real-data strong-unit usability validation (fit health, parameter/band, stability, track, held-out predictive)",
        "scored": False,
        "promotion": "none",
        "design_doc": DESIGN_DOC,
        "prior_stage": {
            "ident_protocol_path": ident_prot,
            "ident_protocol_sha256": _sha_file(contract.ROOT / ident_prot),
            "ident_score_path": ident_score,
            "ident_score_sha256": _sha_file(contract.ROOT / ident_score),
            "ident_results_doc": ident_results_doc,
            "ident_results_doc_sha256": _sha_file(contract.ROOT / ident_results_doc),
            "sim_anchors": {
                "strong_cell": "|c|=0.8, mu_bar=3.0, n=2, T=440, dt=0.25, q=0.02/0.08",
                "E-SEP_RW_vs_OU0.98_AUC": {"F-FREE": 0.947, "F-CAP": 0.933},
                "E-SEP_RW_vs_OU0.95_AUC": {"F-FREE": 0.973, "F-CAP": 0.943},
                "E-SEP_RW_vs_OU0.8_AUC": {"F-FREE": 0.933, "F-CAP": 0.933},
                "E-SEP_RW_vs_OU0.995_AUC": {"F-FREE": 0.640, "F-CAP": 0.600},
                "E-TRACK_strong_RW_abs_corr": {"F-FREE": 0.967, "F-CAP": 0.967},
                "E-TRACK_typical_weak_abs_corr": 0.30,
                "E-ATT_strong_anchors_a_hat_F_FREE": {"0.8": 0.578, "0.95": 0.931, "0.98": 0.969, "0.995": 0.987, "1.0": 0.991},
                "E-QCOLLAPSE_rate_F_FREE": 0.083,
                "E-LEVEL_mean_err_std_range_a1": [0.86, 1.65],
                "E-T_T1760_RW_vs_OU0.98_AUC": 1.0,
                "E-T_T1760_RW_F_FREE_a_hat_med": 0.9976,
                "E-T_T1760_RW_F_FREE_q_hat_med": 0.0046,
                "E-T_T1760_q_contraction_factor": 4.3,
                "E-N_merged_AUC_n2_n8_n32": [0.748, 0.838, 0.863],
                "E-N_n32_a_hat_below_0.5_count_of_40": 8,
                "converged_frac": {"F-CAP": 0.975, "F-FREE": 1.0},
                "hit_cap_frac_main_F_CAP": 0.083,
            },
        },
        "data": {
            "cohort": COHORT,
            "geometry": {
                "bin250": {"bin_ms": 250, "dt_s": 0.25, "fit_bins": 440, "fit_window_s": 110.0,
                            "eval_bins": 280, "eval_window_s": 70.0, "combined_bins": 720,
                            "combined_window_s": 180.0, "fit_eval_contiguous": True},
                "bin50": {"bin_ms": 50, "dt_s": 0.05, "fit_bins": 2200, "fit_window_s": 110.0,
                           "eval_bins": 1400, "eval_window_s": 70.0},
            },
            "bin50_to_bin250_exact_block_sum": True,
            "sha_rule": "file sha256 over raw file bytes; *_y_sha256 over int64 little-endian tobytes of the count matrix",
            "bin250": data_bin250,
            "bin50": data_bin50,
        },
        "strong_unit_rule": {
            "loading_source": "bin250 frozen k=4 P-arm PLDS fit npz key 'C' (n_units x 4)",
            "mean_rate_source": "bin250 fit_counts (440 x n_units) column mean mu_u (counts per 250ms bin)",
            "score": "w_u = sum_j C[u,j]^2 * mu_u = ||C[u]||_2^2 * mu_u",
            "threshold": W_THRESHOLD,
            "rule": "S_a = {u: w_u >= 1.0}, ascending unit id",
            "anchor": "sim strong cell |c|=0.8, mu=3.0 -> w=1.92; |c|=0.8, mu=0.7 -> 0.448; |c|=0.3, mu=3.0 -> 0.27; |c|=0.3, mu=0.7 -> 0.063; threshold 1.0 selects the strong+adequate-count regime",
            "per_animal": strong,
        },
        "fitters": {
            "F-CAP": {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995},
            "F-FREE": {"max_iterations": 300, "rel_tol": 1e-5, "spectral_cap": 0.0},
            "arm": "poisson",
            "k": 1,
            "init": "fit_plds default init_method='jitter' when rng_init is numpy Generator; initialize() caps moment A at 0.995 in both arms",
            "seed_derivation": "fit_seed(grid, animal, seed_idx) = int(sha256('fit|{grid}|{animal}|s{seed_idx}').hexdigest()[:12], 16) % 2**31; arm-independent (paired initialization for F-CAP vs F-FREE)",
            "hit_cap_rule": "spectral_cap > 0 and abs(a_hat - spectral_cap) < 1e-9",
        },
        "grids": {
            "main": {"description": "bin250 fit window [0,440), strong subset S_a, 3 fit seeds; primary arm F-CAP, comparator F-FREE",
                     "dt_s": DT_BIN250, "fit_bins": 440, "subset": "S_a", "seed_idx": SEEDS,
                     "arms": ["F-CAP", "F-FREE"], "n_cells": cells_counts["main"]},
            "split_unit": {"description": "bin250 fit window [0,440), disjoint unit halves A/B (alternating w-rank), seed 0",
                           "dt_s": DT_BIN250, "fit_bins": 440, "subset": "half_A/half_B", "seed_idx": [0],
                           "arms": ["F-CAP", "F-FREE"], "n_cells": cells_counts["split_unit"]},
            "split_time": {"description": "bin250 strong subset S_a on halves of fit window [0,220) and [220,440), seed 0",
                           "dt_s": DT_BIN250, "fit_bins": 220, "windows": [[0, 220], [220, 440]],
                           "subset": "S_a", "seed_idx": [0], "arms": ["F-CAP", "F-FREE"],
                           "n_cells": cells_counts["split_time"]},
            "long_t": {"description": "bin250 concatenated fit+eval window [0,720) (180 s contiguous), strong subset S_a, seed 0",
                       "dt_s": DT_BIN250, "fit_bins": 720, "subset": "S_a", "seed_idx": [0],
                       "arms": ["F-CAP", "F-FREE"], "n_cells": cells_counts["long_t"]},
            "bin50": {"description": "bin50 fit window [0,2200) (110 s), same units S_a, dt=0.05, seed 0",
                      "dt_s": DT_BIN50, "fit_bins": 2200, "subset": "S_a", "seed_idx": [0],
                      "arms": ["F-CAP", "F-FREE"], "n_cells": cells_counts["bin50"]},
            "pred": {"description": "held-out one-step-ahead predictive scoring on eval bins [440,720) for main seed0 fit (K1) vs S0/K4-FULL/EWMA; one cell per animal x arm (K1 arm-specific; baselines shared)",
                     "n_eval_bins": 280, "horizon_bins": 1, "n_grid_max": 200, "mc_draws": 256,
                     "subset": "S_a", "arms": ["F-CAP", "F-FREE"], "n_cells": cells_counts["pred"]},
        },
        "seed_derivation": {
            "fit": "int(sha256('fit|{grid}|{animal}|s{seed_idx}').hexdigest()[:12], 16) % 2**31",
            "pred_mc": "for eval absolute bin j in 440..719: int(sha256('pred|{animal}|{arm_or_baseline}|j{j}').hexdigest()[:12], 16) % 2**31; baseline labels: 'K1-CAP', 'K1-FREE', 'K4-FULL'; S0 and EWMA are exact (no MC)",
            "ewma_halflife": "frozen m6_1a_machinery_v3.ewma_select_halflife on the subset fit window (grid 100..2000 ms)",
        },
        "predictive_scoring": {
            "convention": "y_j predicted from filtered state at j-1 (causal through y_{j-1}); K1 = fitted scalar model filt. on fit+eval subset history; K4-FULL = frozen bin250 k=4 P-arm full-panel params filtered on full-panel fit+eval history, pmf restricted to subset units; S0 = homogeneous Poisson with fit-window mean rate; EWMA = frozen machinery per-unit half-life selection on fit window, one-step rate predictor",
            "nll_convention": "capped=min(y,200); -log(pmf[u,capped]); pmf final bin = tail mass {Y>=200}",
            "primitives": "m6_plds._filter_history, _propagate_gaussian, _pmf_from_gaussian, m6_count_lds_v3.poisson_homogeneous_pmf, m6_1a_machinery_v3.ewma_select_halflife/ewma_states",
            "mean_ratio_definition": "sum_{j,u} E_pred[y_ju] / sum_{j,u} y_ju; K1/K4 E from Poisson mixture mean dt*exp(b_u + C_u m_pred + 0.5 C_u P_pred C_u^T); S0 from dt*rate; EWMA from mu",
        },
        "endpoints": {
            "E-HEALTH": "main cells: converged, finite, em_iterations, hit_cap, fit_loglik_laplace",
            "E-AQ": "per animal x arm median/min/max of a_hat, q_hat across 3 seeds; band of median a_hat: fast<0.90, moderate_ou [0.90,0.965), slow_ou [0.965,0.985), near_unit>=0.985 (anchored to sim E-ATT strong-signal a_hat: 0.8->0.578, 0.95->0.931, 0.98->0.969, 0.995->0.987, 1.0->0.991)",
            "E-CAPDIFF": "paired same-seed main cells: a_hat(F-CAP)-a_hat(F-FREE), q_hat diff, ll diff, hit_cap counts",
            "E-SEED": "per animal x arm min pairwise |corr(z_hat_si, z_hat_sj)| over 3 seeds (demeaned Pearson), max |Delta a_hat| across seeds",
            "E-TRACK": "split_unit: rho_split=|corr(z_hat(A), z_hat(B))| on the 440 fit bins (sign arbitrary), plus |corr(z_hat(A), z_hat(full s0))| and B-side",
            "E-TIME": "split_time: a_hat_w1, a_hat_w2, |Delta a|, q ratio, ll per bin",
            "E-T720": "long_t vs main seed0: Delta a_hat, q ratio, corr(z_hat_720[:440], z_hat_main_s0)",
            "E-RES50": "bin50 vs main seed0: a50, implied a250**0.2 (OU sampling), q50 vs q250*(1-a50^2)/(1-a250^2), stationary-variance consistency q/(1-a^2), corr(z50 block-mean over 5 bins, z250), corr(C50,C250) on subset, median(b50-b250-log(5))",
            "E-PRED": "pred cells: mean NLL, per-unit mean NLL, per-bin mean NLL (280), frac bins K1<S0, delta vs S0/K4-FULL/EWMA, pred_mean_ratio",
        },
        "usability_gates": {
            "primary_arm": "F-CAP",
            "U1-FIT": {"criterion": "main 42 cells: finite fraction == 1.0 and converged fraction >= 0.90", "kind": "verdict"},
            "U2-SEED": {"criterion": "F-CAP: min-pairwise |corr| >= 0.80 in >= 5/7 animals", "kind": "verdict"},
            "U3-TRACK": {"criterion": "F-CAP: split-unit rho_split >= 0.80 in >= 5/7 animals", "kind": "verdict"},
            "U4-PRED": {"criterion": "F-CAP: mean_nll(K1) < mean_nll(S0) in >= 5/7 animals", "kind": "verdict"},
            "U5-TIME": {"criterion": "F-CAP: |a_w1 - a_w2| <= 0.05 in >= 5/7 animals", "kind": "verdict"},
            "U6-RES50": {"criterion": "F-CAP: |a50 - a250**0.2| <= 0.02 in >= 5/7 animals", "kind": "advisory"},
            "U7-T720": {"criterion": "F-CAP: |a720 - a440| <= 0.05 in >= 5/7 animals", "kind": "advisory"},
            "U8-CAP": {"criterion": "descriptive: report hit_cap fraction and paired |Delta a| (no threshold)", "kind": "descriptive"},
            "verdict_rule": "usable_within_scope if U1..U5 all pass; partially_usable if U1 passes and >=3 of U2..U5 pass; else not_usable. Advisory gates never drive the verdict.",
        },
        "gates": {
            "G-DATA": "recorded data file sha256 + panel Y sha256 recomputed; bin50->bin250 block-sum exact; strong unit sets and half splits recomputed from frozen C and fit_counts identical to protocol; panel sums match",
            "G-FIN": "all fitted numbers finite; all fitted tracks finite; pred pmf rowsum error < 1e-9; pred NLL finite; nonconverged cells archived not dropped",
            "G-REPRO": "3 deterministic cells independently re-executed in a fresh process: fit outputs (a_hat,q_hat,ll,iterations,converged,z_hat) exact equality and pred NLL exact equality",
            "G-PROTO": "protocol file SHA-256 equals pinned constant; every cell JSON embeds protocol_sha256 and protocol_recalculated_sha256 equal to pinned; aggregate recomputation matches",
        },
        "promotion": "none",
        "cells_total": int(sum(cells_counts.values())),
    }
    OUT_PATH.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n")
    sha = _sha_file(OUT_PATH)
    print(f"wrote {OUT_PATH} sha256={sha} cells_total={proto['cells_total']}")
    for a in COHORT:
        s = strong[a]
        print(f"  {a}: nsel={s['n_selected']} sum_w={s['sum_w']} units={s['units']} splitA={s['split_unit']['A']} splitB={s['split_unit']['B']}")
    return proto


if __name__ == "__main__":
    main()
