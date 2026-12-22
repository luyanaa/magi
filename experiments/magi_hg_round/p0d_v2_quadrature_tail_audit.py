"""P0-D v2 independent quadrature/tail audit.

New implementation for defect 5.6.  It never imports or calls the old P0-D
integration/tail helpers (``_Quadvals``, ``_quad_tail_scalar``, ``_sb_tail``,
``quadrature_tail_batch``).  The latent Gaussian expectation uses the stable
``p0klmnop_common.stable_gh_nodes`` nodes, the correct upper tails use
``p0klmnop_common.poisson_tail_upper`` / ``nb_tail_upper`` (gammainc/betainc),
and the independent reference uses ``scipy.integrate.quad``.

Old P0-D/P0-B/P1 archives are read only and never modified.  The real panel
joint fit remains HOLD and is not executed here (this module is eval-only and
uses frozen parameters from the old P0-B/P1 archives).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, gammainc, logsumexp

from experiments.magi_hg_round import p0klmnop_common as K
from experiments.magi_hg_round import p2_cosmoothing as p2c
from experiments.magi_hg_round import p2_obs_scaling as p2o

# ---------------------------------------------------------------------------
# Paths, schemas, frozen constants
# ---------------------------------------------------------------------------
CELL_DIR = "results/magi_hg/p0d_v2_quadrature_tail_audit_cells"
SCORE_PATH = "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json"
VALIDATION_PATH = "results/magi_hg/p0d_v2_quadrature_tail_audit_validation.json"
OLD_SCORE_PATH = "results/magi_hg/p0d_quadrature_tail_audit_score.json"
OLD_VALIDATION_PATH = "results/magi_hg/p0d_quadrature_tail_audit_validation.json"
CELL_SCHEMA = "magi_hg.p0d_v2_quadrature_tail_audit.cell.v1"
SCORE_SCHEMA = "magi_hg.p0d_v2_quadrature_tail_audit.score.v1"
VALIDATION_SCHEMA = "magi_hg.p0d_v2_quadrature_tail_audit.validation.v1"

ARMS = ("S0", "S1", "S2", "S3", "S4_uncal")
GH_ORDERS = (16, 32, 64, 128, 256, 512, 1024)
GH_ORDER_MAX = 1024
GH_LP_TOL = 1e-5
GH_TAIL_TOL = 1e-5
QUAD_TOL = 1e-6
QUAD_NWORST = 20
TAIL_UNIT_TOL = 1e-12
UNIT_TAIL_TOL = 1e-12
MOMENT_TOL = 1e-5
MEAN_PRESERVE_TOL = 1e-6
ARCHIVE_NLL_TOL = 5e-3
MOMENT_ORDERS = (256, 512, 1024)
DECODER_REPRO_TOL = 1e-6
S3_S_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
S3_TRAIN_ORIGINS = tuple(200 + 4 * i for i in range(60))
S3_TRAIN_HORIZON = 4
S3_TIE_TOL = 1e-12
SEED_PREFIX = "p0d2_quad_v1"
TAIL_THRESHOLDS = tuple(K.TAIL_THRESHOLDS)
GATES = (
    "D2-PROTO",
    "D2-DATA",
    "D2-UNIT",
    "D2-GH",
    "D2-QUAD",
    "D2-TAIL",
    "D2-MOMENT",
    "D2-REPRO",
    "D2-ARCHIVE",
)
GATE_THRESHOLDS = {
    "gh_lp_tol": GH_LP_TOL,
    "gh_tail_tol": GH_TAIL_TOL,
    "quad_tol": QUAD_TOL,
    "unit_tail_tol": UNIT_TAIL_TOL,
    "moment_tol": MOMENT_TOL,
    "mean_preserve_tol": MEAN_PRESERVE_TOL,
    "archive_nll_tol": ARCHIVE_NLL_TOL,
}
TINY = 1e-300
LOG_NLL_FLOOR = math.log(TINY)
LOG_DT = math.log(float(K.DT))
TWO_PI_LOG = math.log(2.0 * math.pi)
GOLDEN_SQRT = math.sqrt(2.0 * math.pi)
QUAD_ZMAX = 38.0
SCOPE_NOTE = (
    "P0-D v2 quadrature/tail defect audit on the same six mice used by P0-B/P1/P0-D; "
    "different endpoints/dimensions, not an independent cohort replication; "
    "real 6-mouse joint drift fit remains HOLD and is not executed."
)


def _cell_path(animal: str) -> str:
    return f"{CELL_DIR}/{animal}_p0d_v2_quadrature_tail_audit_cell.json"


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "scored": False,
        "promotion": "none",
        "scope_note": SCOPE_NOTE,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
    }


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _thresholds() -> dict:
    return {
        "arms": list(ARMS),
        "gh_orders": list(GH_ORDERS),
        "gh_lp_tol": GH_LP_TOL,
        "gh_tail_tol": GH_TAIL_TOL,
        "quad_tol": QUAD_TOL,
        "quad_nworst": QUAD_NWORST,
        "tail_unit_tol": TAIL_UNIT_TOL,
        "unit_tail_tol": UNIT_TAIL_TOL,
        "moment_tol": MOMENT_TOL,
        "moment_orders": list(MOMENT_ORDERS),
        "mean_preserve_tol": MEAN_PRESERVE_TOL,
        "archive_nll_tol": ARCHIVE_NLL_TOL,
        "decoder_repro_tol": DECODER_REPRO_TOL,
        "s3_s_grid": list(S3_S_GRID),
        "s3_train_origins": list(S3_TRAIN_ORIGINS),
        "s3_train_horizon": S3_TRAIN_HORIZON,
        "s3_tie_tol": S3_TIE_TOL,
        "tail_thresholds": list(TAIL_THRESHOLDS),
        "seed_prefix": SEED_PREFIX,
        "gate_thresholds": dict(GATE_THRESHOLDS),
    }


def _all_finite_strict(obj: Any) -> bool:
    if isinstance(obj, dict):
        return all(_all_finite_strict(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite_strict(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if obj is None:
        return False
    if isinstance(obj, (str, bool, int, np.integer, np.bool_)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    return False


def _approx_equal(a: Any, b: Any, tol: float = 1e-12) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_approx_equal(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_approx_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (isinstance(a, bool) and isinstance(b, bool) and a == b)
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(
        b, (int, float, np.integer, np.floating)
    ):
        return bool(math.isfinite(float(a)) and math.isfinite(float(b))
                    and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b))))
    return a == b


# ---------------------------------------------------------------------------
# Protocol / archive checks
# ---------------------------------------------------------------------------
def _verify_proto(proto: dict) -> dict:
    info = K.sha_check_protocol(proto)
    po = proto.get("p0d_v2", {})
    co = proto.get("common", {})
    scope = proto.get("scope", {})
    checks = {
        "protocol_sha_ok": bool(info.get("ok") is True),
        "common_animals_ok": co.get("animals") == list(K.ANIMALS),
        "common_probes_ok": co.get("probes") == list(K.PROBES),
        "common_dt_ok": co.get("dt") == float(K.DT),
        "common_bins_ok": (
            co.get("fit_bins") == int(K.FIT_BINS)
            and co.get("eval_bins") == int(K.EVAL_BINS)
            and co.get("total_bins") == int(K.TOTAL_BINS)
        ),
        "common_origins_ok": co.get("origins") == list(K.ORIGINS),
        "common_horizon_ok": co.get("horizon") == int(K.HORIZON),
        "common_gh_ok": (
            co.get("gh_order_max") == GH_ORDER_MAX
            and co.get("gh_order_grid") == list(GH_ORDERS)
        ),
        "common_counts_cache_ok": co.get("counts_cache") == K.COUNTS_CACHE,
        "common_seed_ok": (
            co.get("new_seed_prefixes", {}).get("p0d_v2") == SEED_PREFIX
        ),
        "arms_ok": po.get("arms") == list(ARMS),
        "gh_orders_ok": po.get("gh_orders") == list(GH_ORDERS),
        "gh_lp_tol_ok": po.get("gh_lp_tol") == GH_LP_TOL,
        "gh_tail_tol_ok": po.get("gh_tail_tol") == GH_TAIL_TOL,
        "quad_tol_ok": po.get("quad_tol") == QUAD_TOL,
        "quad_nworst_ok": po.get("quad_nworst") == QUAD_NWORST,
        "tail_unit_tol_ok": po.get("tail_unit_tol") == TAIL_UNIT_TOL,
        "unit_tail_tol_ok": po.get("unit_tail_tol") == UNIT_TAIL_TOL,
        "moment_tol_ok": po.get("moment_tol") == MOMENT_TOL,
        "mean_preserve_tol_ok": po.get("mean_preserve_tol") == MEAN_PRESERVE_TOL,
        "archive_nll_tol_ok": po.get("archive_nll_tol") == ARCHIVE_NLL_TOL,
        "s3_s_grid_ok": po.get("s3_s_grid") == list(S3_S_GRID),
        "s3_train_origins_ok": po.get("s3_train_origins") == list(S3_TRAIN_ORIGINS),
        "s3_train_horizon_ok": po.get("s3_train_horizon") == S3_TRAIN_HORIZON,
        "s3_tie_tol_ok": po.get("s3_tie_tol") == S3_TIE_TOL,
        "tail_thresholds_ok": po.get("tail_thresholds") == list(TAIL_THRESHOLDS),
        "seed_prefix_ok": po.get("seed_prefix") == SEED_PREFIX,
        "gates_ok": po.get("gates") == list(GATES),
        "gate_thresholds_ok": po.get("gate_thresholds") == GATE_THRESHOLDS,
        "hold_scope_ok": (
            scope.get("real_panel_joint_fit_authorized") is False
            and scope.get("real_panel_joint_fit_executed") is False
            and proto.get("scored") is False
            and proto.get("promotion") == "none"
        ),
    }
    return {k: bool(v) for k, v in checks.items()}


def _load_old_bundle(proto: dict, animal: str) -> tuple[dict, dict]:
    p0b_path = K.old_p0b_cell_path(animal)
    p1_path = K.old_p1_cell_path(animal)
    p0d_path = K.old_p0d_cell_path(animal)
    p0b = K.load_json(p0b_path)
    p1_cell = K.load_json(p1_path)
    old_p0d = K.load_json(p0d_path)
    old_score = K.load_json(OLD_SCORE_PATH)
    old_val = K.load_json(OLD_VALIDATION_PATH)
    p0b_sha = K.sha_file(p0b_path)
    p1_sha = K.sha_file(p1_path)
    p0d_sha = K.sha_file(p0d_path)
    score_sha = K.sha_file(OLD_SCORE_PATH)
    val_sha = K.sha_file(OLD_VALIDATION_PATH)
    refs = proto.get("references", {})
    score_ref = str(refs.get("p0d_score", {}).get("sha256", "") or "")
    val_ref = str(refs.get("p0d_validation", {}).get("sha256", "") or "")
    old_archives = old_p0d.get("archives", {})
    score_entry = old_score.get("cells", {}).get(animal, {})
    entry_sha_ok = bool(
        score_entry.get("sha256") == p0d_sha
        and score_entry.get("path") == p0d_path
    )
    p0b_sha_ok = bool(old_archives.get("p0b_cell_sha256") == p0b_sha)
    p1_sha_ok = bool(old_archives.get("p1_cell_sha256") == p1_sha)
    score_sha_ok = bool(score_ref and score_sha == score_ref)
    val_sha_ok = bool(val_ref and val_sha == val_ref)
    old_val_pass = bool(old_val.get("pass") is True)
    old_gates = old_score.get("gates", {})
    old_readonly = {
        "p0b_cell_path": p0b_path,
        "p0b_cell_sha256": p0b_sha,
        "p1_cell_path": p1_path,
        "p1_cell_sha256": p1_sha,
        "p0d_cell_path": p0d_path,
        "p0d_cell_sha256": p0d_sha,
        "old_p0d_score_path": OLD_SCORE_PATH,
        "old_p0d_score_sha256": score_sha,
        "old_p0d_validation_path": OLD_VALIDATION_PATH,
        "old_p0d_validation_sha256": val_sha,
        "old_p0d_score_sha_matches_protocol": score_sha_ok,
        "old_p0d_validation_sha_matches_protocol": val_sha_ok,
        "p0b_cell_sha_matches_old_p0d_archive": p0b_sha_ok,
        "p1_cell_sha_matches_old_p0d_archive": p1_sha_ok,
        "p0d_cell_sha_matches_old_score_entry": entry_sha_ok,
        "old_p0d_score_verdict": str(old_score.get("verdict", "")),
        "old_p0d_score_gates": {str(k): bool(v) for k, v in old_gates.items()},
        "old_p0d_validation_pass": old_val_pass,
        "old_p0d_cell_gh_pass": bool(old_p0d.get("gh_pass", False)),
        "old_p0d_cell_tail_pass": bool(old_p0d.get("tail_pass", False)),
        "old_p0d_cell_quad_pass": bool(
            old_p0d.get("quad_crosscheck", {}).get("pass", False)
        ),
        "old_p0d_cell_archive_pass": bool(
            old_p0d.get("archive_consistency", {}).get("pass", False)
        ),
        "readonly_ok": bool(
            score_sha_ok and val_sha_ok and old_val_pass and entry_sha_ok
            and p0b_sha_ok and p1_sha_ok
        ),
    }
    bundle = {
        "p0b": p0b,
        "p1_cell": p1_cell,
        "old_p0d": old_p0d,
        "old_score": old_score,
        "old_val": old_val,
        "p0b_path": p0b_path,
        "p1_path": p1_path,
        "p0d_path": p0d_path,
        "old_readonly": old_readonly,
    }
    return bundle, old_readonly


def _compute_data_checks(animal: str, Y: np.ndarray, bundle: dict) -> tuple[dict, bool]:
    p0b = bundle["p0b"]
    p1_cell = bundle["p1_cell"]
    old_info = bundle["old_readonly"]
    counts_sha_actual = K.counts_sha_full(Y)
    shape = [int(x) for x in Y.shape]
    p0b_src = p0b.get("source", {})
    p1_src = p1_cell.get("source", {})
    p0b_probes = [int(x) for x in p0b_src.get("probe_indices", [])]
    p1_probes = [int(x) for x in p1_src.get("probe_indices", [])]
    p0b_pool = [int(x) for x in p0b_src.get("pool_indices", [])]
    p1_pool = [int(x) for x in p1_src.get("pool_indices", [])]
    p0b_window = p0b_src.get("window_s_half_open")
    p1_window = p1_src.get("window_s_half_open")
    p0b_m3 = p0b_src.get("all_m3_windows_s_half_open")
    p1_m3 = p1_src.get("all_m3_windows_s_half_open")
    s3_target_max = max(S3_TRAIN_ORIGINS) + S3_TRAIN_HORIZON - 1
    s3_window_ok = bool(
        s3_target_max <= int(K.FIT_BINS) - 1
        and s3_target_max < min(K.ORIGINS)
        and s3_target_max < int(K.TOTAL_BINS)
    )
    g0 = p0b.get("gdata_checks", {})
    g1 = p1_cell.get("gdata_checks", {})
    checks = {
        "cache_read_ok": True,
        "counts_shape_actual": shape,
        "counts_shape_expected": [int(K.TOTAL_BINS), 40],
        "counts_sha_actual": counts_sha_actual,
        "counts_sha_p0b": str(p0b_src.get("counts_sha256", "")),
        "counts_sha_p1": str(p1_src.get("counts_sha256", "")),
        "counts_sha_match_p0b": bool(
            counts_sha_actual == p0b_src.get("counts_sha256")
        ),
        "counts_sha_match_p1": bool(
            counts_sha_actual == p1_src.get("counts_sha256")
        ),
        "counts_shape_ok": bool(shape == [int(K.TOTAL_BINS), 40]),
        "p0b_shape_match": bool(shape == [int(x) for x in p0b_src.get("counts_shape", [])]),
        "p1_shape_match": bool(shape == [int(x) for x in p1_src.get("counts_shape", [])]),
        "probes_match": bool(
            p0b_probes == list(K.PROBES) and p1_probes == list(K.PROBES)
        ),
        "pool_match": bool(
            p0b_pool == list(K.POOL) and p1_pool == list(K.POOL)
        ),
        "window_match": bool(
            p0b_window == p1_window and p0b_window is not None
        ),
        "all_m3_windows_match": bool(p0b_m3 == p1_m3 and p0b_m3 is not None),
        "p0b_gdata_checks": bool(all(bool(v) for v in g0.values()) and bool(g0)),
        "p1_gdata_checks": bool(all(bool(v) for v in g1.values()) and bool(g1)),
        "p0b_cell_sha_ok": bool(
            old_info.get("p0b_cell_sha_matches_old_p0d_archive") is True
        ),
        "p1_cell_sha_ok": bool(
            old_info.get("p1_cell_sha_matches_old_p0d_archive") is True
        ),
        "old_p0d_score_entry_sha_ok": bool(
            old_info.get("p0d_cell_sha_matches_old_score_entry") is True
        ),
        "old_p0d_score_sha_protocol_ok": bool(
            old_info.get("old_p0d_score_sha_matches_protocol") is True
        ),
        "old_p0d_validation_sha_protocol_ok": bool(
            old_info.get("old_p0d_validation_sha_matches_protocol") is True
        ),
        "s3_training_window_only": bool(s3_window_ok),
    }
    bool_vals = [v for v in checks.values() if isinstance(v, bool)]
    data_ok = bool(len(bool_vals) > 0 and all(bool_vals))
    return checks, data_ok


# ---------------------------------------------------------------------------
# Stable GH and tail primitives (all new / independent)
# ---------------------------------------------------------------------------
def _poisson_lp_raw_from_mu(mu: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    log_mu = np.log(np.maximum(mu_a, TINY))
    lp = np.where(y_a == 0.0, 0.0, y_a * log_mu) - mu_a - gammaln(y_a + 1.0)
    return lp


def _poisson_lp_raw_from_logmean(lm: np.ndarray, y: np.ndarray) -> np.ndarray:
    lm_a = np.asarray(lm, dtype=np.float64)
    rate = np.exp(np.clip(lm_a, -745.0, 700.0))
    return _poisson_lp_raw_from_mu(rate, y)


def _poisson_point_lp(mu: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(_poisson_lp_raw_from_mu(mu, y), LOG_NLL_FLOOR)


def _nb_lp_new(mu: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    out = np.empty(mu_a.shape, dtype=np.float64)
    pos = v_a > 0.0
    if np.any(~pos):
        out[~pos] = _poisson_point_lp(mu_a[~pos], y_a[~pos])
    if np.any(pos):
        mup = np.maximum(mu_a[pos], TINY)
        vp = v_a[pos]
        yy = y_a[pos]
        r = np.where(vp <= 700.0, 1.0 / np.expm1(np.minimum(vp, 700.0)), TINY)
        log_mu = np.log(mup)
        log_r = np.log(r)
        log_rm = np.logaddexp(log_r, log_mu)
        log_p = log_r - log_rm
        log_1mp = log_mu - log_rm
        lp = (
            gammaln(yy + r)
            - gammaln(r)
            - gammaln(yy + 1.0)
            + r * log_p
            + yy * log_1mp
        )
        out[pos] = np.maximum(lp, LOG_NLL_FLOOR)
    return out


def _poisson_tail_matrix(lam: np.ndarray, thresholds: tuple[int, ...]) -> np.ndarray:
    lam_a = np.asarray(lam, dtype=np.float64).reshape(-1)
    out = np.empty((lam_a.size, len(thresholds)), dtype=np.float64)
    for ki, k in enumerate(thresholds):
        out[:, ki] = K.poisson_tail_upper(float(k), lam_a)
    return out


def _nb_tail_matrix(mu: np.ndarray, v: np.ndarray,
                    thresholds: tuple[int, ...]) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64).reshape(-1)
    v_a = np.asarray(v, dtype=np.float64).reshape(-1)
    out = np.empty((mu_a.size, len(thresholds)), dtype=np.float64)
    tiny = v_a <= 1e-8
    pos = ~tiny
    for ki, k in enumerate(thresholds):
        if np.any(tiny):
            out[tiny, ki] = K.poisson_tail_upper(float(k), mu_a[tiny])
        if np.any(pos):
            mup = np.maximum(mu_a[pos], TINY)
            vp = v_a[pos]
            r = np.where(vp <= 700.0, 1.0 / np.expm1(np.minimum(vp, 700.0)), TINY)
            out[pos, ki] = K.nb_tail_upper(float(k), mup, r)
    return out


def _gh_adaptive_arm(log_mean: np.ndarray, v: np.ndarray, y: np.ndarray,
                     thresholds: tuple[int, ...], orders: tuple[int, ...],
                     lp_tol: float, tail_tol: float,
                     need_tail: bool = True) -> dict:
    lm = np.asarray(log_mean, dtype=np.float64).reshape(-1).copy()
    vv = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    yy = np.asarray(y, dtype=np.float64).reshape(-1)
    n = lm.size
    pos = vv > 0.0
    neg = ~pos
    lp_neg = None
    tail_neg = None
    if np.any(neg):
        lp_neg = _poisson_lp_raw_from_logmean(lm[neg], yy[neg])
        if need_tail:
            lam_neg = np.exp(np.clip(lm[neg], -745.0, 700.0))
            tail_neg = _poisson_tail_matrix(lam_neg, thresholds)
    lp_seq: list[np.ndarray] = []
    tail_seq: list[np.ndarray] = []
    lgamma_y = gammaln(yy + 1.0)
    pos_idx = np.flatnonzero(pos)
    chunk = 256
    for order in orders:
        z, w = K.stable_gh_nodes(order)
        with np.errstate(divide="ignore"):
            logw = np.log(w)
        lp_cur = np.empty(n, dtype=np.float64)
        tail_cur = np.empty((n, len(thresholds)), dtype=np.float64) if need_tail else None
        if np.any(neg):
            lp_cur[neg] = lp_neg
            if need_tail:
                tail_cur[neg] = tail_neg
        for start in range(0, pos_idx.size, chunk):
            idx = pos_idx[start:start + chunk]
            lm_c = lm[idx]
            v_c = vv[idx]
            y_c = yy[idx]
            sd = np.sqrt(v_c)
            eta = lm_c[:, None] + sd[:, None] * z[None, :]
            ec = np.clip(eta, -745.0, 700.0)
            lam = np.exp(ec)
            cond = y_c[:, None] * ec - lam - lgamma_y[idx][:, None]
            lp_cur[idx] = logsumexp(logw[None, :] + cond, axis=1)
            if need_tail:
                for ki, k in enumerate(thresholds):
                    tv = K.poisson_tail_upper(float(k), lam)
                    tail_cur[idx, ki] = tv @ w
        lp_seq.append(lp_cur)
        if need_tail:
            tail_seq.append(tail_cur)

    def _select(seq: list[np.ndarray], tol: float, is_tail: bool) -> dict:
        last_pair = np.abs(seq[-1] - seq[-2])
        if last_pair.ndim == 2:
            last_pair_max = float(np.max(last_pair))
        else:
            last_pair_max = float(np.max(last_pair))
        for idx in range(1, len(seq)):
            d = np.abs(seq[idx] - seq[idx - 1])
            maxd = float(np.max(d))
            if maxd <= tol:
                if is_tail:
                    pdiff = np.max(d, axis=1)
                else:
                    pdiff = d
                return {
                    "value": seq[idx],
                    "order_index": int(idx),
                    "order_used": int(orders[idx]),
                    "max_refine_diff": float(maxd),
                    "pointwise_diff": pdiff,
                    "converged": True,
                    "terminal_order": int(orders[-1]),
                    "terminal_max_refine_diff": last_pair_max,
                }
        idx = len(seq) - 1
        d = np.abs(seq[idx] - seq[idx - 1])
        if is_tail:
            pdiff = np.max(d, axis=1)
        else:
            pdiff = d
        return {
            "value": seq[idx],
            "order_index": int(idx),
            "order_used": int(orders[idx]),
            "max_refine_diff": float(np.max(d)),
            "pointwise_diff": pdiff,
            "converged": False,
            "terminal_order": int(orders[-1]),
            "terminal_max_refine_diff": last_pair_max,
        }

    sel_lp = _select(lp_seq, lp_tol, False)
    result = {
        "value_lp": sel_lp["value"],
        "point_diff_lp": sel_lp["pointwise_diff"],
        "logprob_order_used": sel_lp["order_used"],
        "logprob_max_refine_diff": sel_lp["max_refine_diff"],
        "logprob_converged": sel_lp["converged"],
        "logprob_terminal_order": sel_lp["terminal_order"],
        "logprob_terminal_max_refine_diff": sel_lp["terminal_max_refine_diff"],
        "logprob_order_index": sel_lp["order_index"],
    }
    if need_tail:
        sel_tail = _select(tail_seq, tail_tol, True)
        max_idx = max(sel_lp["order_index"], sel_tail["order_index"])
        cross_lp_diff = float(np.max(np.abs(lp_seq[max_idx] - sel_lp["value"])))
        cross_tail_diff = float(np.max(np.abs(tail_seq[max_idx] - sel_tail["value"])))
        result.update({
            "value_tail": sel_tail["value"],
            "point_diff_tail": sel_tail["pointwise_diff"],
            "tail_order_used": sel_tail["order_used"],
            "tail_max_refine_diff": sel_tail["max_refine_diff"],
            "tail_converged": sel_tail["converged"],
            "tail_terminal_order": sel_tail["terminal_order"],
            "tail_terminal_max_refine_diff": sel_tail["terminal_max_refine_diff"],
            "tail_order_index": sel_tail["order_index"],
            "cross_order_used": int(orders[max_idx]),
            "cross_logprob_max_abs_diff": cross_lp_diff,
            "cross_tail_max_abs_diff": cross_tail_diff,
            "cross_max_abs_diff": float(max(cross_lp_diff, cross_tail_diff)),
        })
    return result


def _unit_tail_checks() -> dict:
    thresholds = TAIL_THRESHOLDS
    poisson_cases = []
    nb_cases = []
    poisson_max = 0.0
    nb_max = 0.0
    monotone_ok = True
    finite_ok = True
    in_unit_ok = True

    def dir_poisson(k: int, lam: float, ymax: int = 500) -> float:
        if lam <= 0.0:
            return 0.0
        logs = [
            -lam + y * math.log(lam) - math.lgamma(y + 1.0)
            for y in range(int(k), ymax + 1)
        ]
        return math.fsum(math.exp(x) if x > -745.0 else 0.0 for x in logs)

    def dir_nb(k: int, lam: float, r: float, ymax: int = 1200) -> float:
        if lam <= 0.0:
            return 0.0
        p = r / (r + lam)
        lp = math.log(p)
        lq = math.log(lam / (r + lam))
        lgr = math.lgamma(r)
        logs = [
            math.lgamma(y + r) - lgr - math.lgamma(y + 1.0)
            + r * lp + y * lq
            for y in range(int(k), ymax + 1)
        ]
        return math.fsum(math.exp(x) if x > -745.0 else 0.0 for x in logs)

    for lam in (0.7, 2.3, 5.0):
        vals = []
        for k in thresholds:
            direct = dir_poisson(int(k), float(lam))
            got = float(K.poisson_tail_upper(float(k), float(lam)))
            diff = abs(got - direct)
            poisson_max = max(poisson_max, diff)
            finite_ok = finite_ok and math.isfinite(got) and math.isfinite(direct)
            in_unit_ok = in_unit_ok and -1e-15 <= got <= 1.0 + 1e-15
            vals.append(got)
            poisson_cases.append({
                "k": int(k), "lam": float(lam), "reference_direct_sum": float(direct),
                "value": float(got), "abs_diff": float(diff),
            })
        for i in range(len(vals) - 1):
            if vals[i + 1] > vals[i] + 1e-15:
                monotone_ok = False
    for r in (0.8, 2.5, 7.0):
        for lam in (0.7, 2.3, 5.0):
            vals = []
            for k in thresholds:
                direct = dir_nb(int(k), float(lam), float(r))
                got = float(K.nb_tail_upper(float(k), float(lam), float(r)))
                diff = abs(got - direct)
                nb_max = max(nb_max, diff)
                finite_ok = finite_ok and math.isfinite(got) and math.isfinite(direct)
                in_unit_ok = in_unit_ok and -1e-15 <= got <= 1.0 + 1e-15
                vals.append(got)
                nb_cases.append({
                    "k": int(k), "lam": float(lam), "r": float(r),
                    "reference_direct_sum": float(direct),
                    "value": float(got), "abs_diff": float(diff),
                })
            for i in range(len(vals) - 1):
                if vals[i + 1] > vals[i] + 1e-15:
                    monotone_ok = False
    max_diff = max(poisson_max, nb_max)
    ok = bool(
        math.isfinite(max_diff) and max_diff <= UNIT_TAIL_TOL
        and monotone_ok and finite_ok and in_unit_ok
    )
    return {
        "tol": UNIT_TAIL_TOL,
        "n_poisson_cases": len(poisson_cases),
        "n_nb_cases": len(nb_cases),
        "poisson_max_abs_diff": float(poisson_max),
        "nb_max_abs_diff": float(nb_max),
        "max_abs_diff": float(max_diff),
        "monotone_ok": bool(monotone_ok),
        "finite_ok": bool(finite_ok),
        "in_unit_ok": bool(in_unit_ok),
        "poisson_cases": poisson_cases,
        "nb_cases": nb_cases,
        "ok": ok,
    }


def _gh_moments_nodes(log_mean: np.ndarray, v: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    lm = np.asarray(log_mean, dtype=np.float64).reshape(-1)
    vv = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    z, w = K.stable_gh_nodes(order)
    n = lm.size
    mean = np.empty(n, dtype=np.float64)
    var = np.empty(n, dtype=np.float64)
    chunk = 512
    for start in range(0, n, chunk):
        idx = slice(start, min(start + chunk, n))
        lm_c = lm[idx]
        sd = np.sqrt(np.maximum(vv[idx], 0.0))
        eta = lm_c[:, None] + sd[:, None] * z[None, :]
        lam = np.exp(np.clip(eta, -745.0, 700.0))
        m1 = lam @ w
        m2 = (lam + lam * lam) @ w
        mean[idx] = m1
        var[idx] = np.maximum(m2 - m1 * m1, 0.0)
    return mean, var


def _analytic_moments(log_mean: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lm = np.asarray(log_mean, dtype=np.float64)
    vv = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    mean = np.exp(np.clip(lm + 0.5 * vv, -745.0, 700.0))
    var = mean + mean * mean * np.maximum(np.expm1(vv), 0.0)
    return mean, var


def _quad_logprob_point(s: float, v: float, y: float) -> float:
    if v <= 0.0:
        rate = math.exp(min(max(s, -745.0), 700.0))
        raw = float(_poisson_lp_raw_from_mu(np.array([rate]), np.array([y]))[0])
        return float(max(raw, LOG_NLL_FLOOR))
    sd = math.sqrt(v)
    lg = math.lgamma(y + 1.0)

    def h(z: float) -> float:
        eta = s + sd * z
        ec = min(max(eta, -745.0), 700.0)
        lam = math.exp(ec)
        return y * ec - lam - lg - 0.5 * z * z

    a, b = -QUAD_ZMAX, QUAD_ZMAX
    for _ in range(120):
        m1 = a + (b - a) / 3.0
        m2 = b - (b - a) / 3.0
        if h(m1) < h(m2):
            a = m1
        else:
            b = m2
    z_star = 0.5 * (a + b)
    hmax = max(h(z_star), h(-QUAD_ZMAX), h(QUAD_ZMAX))
    if not math.isfinite(hmax):
        return float(LOG_NLL_FLOOR)

    def integrand(z: float) -> float:
        hz = h(z)
        if hz - hmax < -745.0:
            return 0.0
        return math.exp(hz - hmax)

    pts = [z_star] if -QUAD_ZMAX + 1e-9 < z_star < QUAD_ZMAX - 1e-9 else None
    val, _err = quad(
        integrand, -QUAD_ZMAX, QUAD_ZMAX, points=pts,
        epsabs=1e-13, epsrel=1e-11, limit=500,
    )
    if val <= 0.0 or not math.isfinite(val):
        return float(LOG_NLL_FLOOR)
    lp = hmax + math.log(val) - 0.5 * TWO_PI_LOG
    return float(max(lp, LOG_NLL_FLOOR))


def _quad_tail_point(s: float, v: float, thresholds: tuple[int, ...]) -> np.ndarray:
    out = np.empty(len(thresholds), dtype=np.float64)
    if v <= 0.0:
        rate = math.exp(min(max(s, -745.0), 700.0))
        for ki, k in enumerate(thresholds):
            out[ki] = float(K.poisson_tail_upper(float(k), rate))
        return out
    sd = math.sqrt(v)
    norm = 1.0 / GOLDEN_SQRT
    for ki, k in enumerate(thresholds):
        kk = float(k)

        def integrand(z: float) -> float:
            eta = s + sd * z
            ec = min(max(eta, -745.0), 700.0)
            lam = math.exp(ec)
            tail = float(K.poisson_tail_upper(kk, lam))
            return tail * math.exp(-0.5 * z * z) * norm

        val, _err = quad(
            integrand, -QUAD_ZMAX, QUAD_ZMAX,
            epsabs=1e-12, epsrel=1e-11, limit=400,
        )
        out[ki] = float(val) if math.isfinite(val) else 0.0
    return out


def _forecast_from_filter(ms: np.ndarray, Ps: np.ndarray, A: np.ndarray, Q: np.ndarray,
                          W: np.ndarray, a: np.ndarray, origins: tuple[int, ...],
                          horizon: int) -> tuple[np.ndarray, np.ndarray]:
    O = len(origins)
    m = W.shape[0]
    eta = np.empty((O, horizon, m), dtype=np.float64)
    vp = np.empty((O, horizon, m), dtype=np.float64)
    for oi, r0 in enumerate(origins):
        r0 = int(r0)
        m_pred = np.asarray(ms[r0 - 1], dtype=np.float64).copy()
        P_prev = np.asarray(Ps[r0 - 1], dtype=np.float64)
        P_pred = 0.5 * (P_prev + P_prev.T)
        for hi in range(horizon):
            m_pred = A @ m_pred
            P_pred = A @ P_pred @ A.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
            eta[oi, hi] = a + W @ m_pred
            vp[oi, hi] = np.einsum("ij,jk,ik->i", W, P_pred, W)
    return eta, vp


def _select_s3_scales_new(eta_train: np.ndarray, vp_train: np.ndarray,
                          obs_train: np.ndarray) -> tuple[list[float], dict]:
    vp_train = np.maximum(np.asarray(vp_train, dtype=np.float64), 0.0)
    selected: list[float] = []
    per_probe: dict[str, dict] = {}
    for ui, probe in enumerate(K.PROBES):
        eb = eta_train[:, :, ui]
        vp = vp_train[:, :, ui]
        yy = obs_train[:, :, ui].astype(np.float64)
        mu_tr, _ = _analytic_moments(LOG_DT + eb, vp)
        y_flat = yy.reshape(-1)
        nll_by_s = []
        for s in S3_S_GRID:
            if s == 0.0:
                lp = _poisson_point_lp(mu_tr.reshape(-1), y_flat)
            else:
                lm_s = (LOG_DT + eb - 0.5 * (s - 1.0) * vp).reshape(-1)
                v_s = (s * vp).reshape(-1)
                sel = _gh_adaptive_arm(
                    lm_s, v_s, y_flat, TAIL_THRESHOLDS, GH_ORDERS,
                    GH_LP_TOL, GH_TAIL_TOL, need_tail=False,
                )
                lp = np.maximum(sel["value_lp"], LOG_NLL_FLOOR)
            nll_by_s.append(float(np.mean(-lp.reshape(yy.shape))))
        best_idx = 0
        best_val = nll_by_s[0]
        for idx in range(1, len(S3_S_GRID)):
            if nll_by_s[idx] < best_val - S3_TIE_TOL:
                best_val = nll_by_s[idx]
                best_idx = idx
        best_s = float(S3_S_GRID[best_idx])
        selected.append(best_s)
        per_probe[str(probe)] = {
            "s_selected": best_s,
            "selected_grid_index": int(best_idx),
            "train_nll_by_s": [float(x) for x in nll_by_s],
            "train_nll_mean": float(best_val),
        }
    s_vec = np.asarray(selected, dtype=np.float64)
    target_min = int(min(S3_TRAIN_ORIGINS))
    target_max = int(max(S3_TRAIN_ORIGINS) + S3_TRAIN_HORIZON - 1)
    meta = {
        "per_probe": per_probe,
        "s_selected_by_probe": [float(x) for x in selected],
        "s_selected_mean": float(np.mean(s_vec)),
        "s_selected_min": float(np.min(s_vec)),
        "s_selected_max": float(np.max(s_vec)),
        "n_zero": int(np.sum(s_vec == 0.0)),
        "n_one": int(np.sum(s_vec == 1.0)),
        "no_eval_window_data_used": bool(
            target_max <= int(K.FIT_BINS) - 1
            and target_max < min(K.ORIGINS)
            and target_max < int(K.TOTAL_BINS)
        ),
        "train_origins": [int(x) for x in S3_TRAIN_ORIGINS],
        "train_horizon": int(S3_TRAIN_HORIZON),
        "train_window_min_origin": target_min,
        "train_window_max_target_bin": target_max,
        "fit_bins": int(K.FIT_BINS),
        "s_grid": [float(x) for x in S3_S_GRID],
        "tie_tol": float(S3_TIE_TOL),
        "animal": "",
    }
    return selected, meta


def _arm_nll(logp: np.ndarray, shape: tuple[int, int, int]) -> dict:
    lp = np.maximum(np.asarray(logp, dtype=np.float64), LOG_NLL_FLOOR).reshape(shape)
    nll = -lp
    return {
        "all": float(np.mean(nll)),
        "h4": float(np.mean(nll[:, 3, :])),
        "h8": float(np.mean(nll[:, 7, :])),
    }


# ---------------------------------------------------------------------------
# Gate / consistency helpers
# ---------------------------------------------------------------------------
def _gh_gate_report(gh: dict, tol_lp: float = GH_LP_TOL,
                    tol_tail: float = GH_TAIL_TOL) -> tuple[bool, dict]:
    per_arm = {}
    consistent = True
    for arm in ARMS:
        g = gh.get(arm)
        if not isinstance(g, dict):
            consistent = False
            per_arm[arm] = {"ok": False, "reason": "missing"}
            continue
        if arm == "S0":
            expected_method = "exact_poisson"
        elif arm == "S1":
            expected_method = "exact_nb_closed_form"
        else:
            expected_method = "adaptive_gh"
        if arm in ("S0", "S1"):
            req = [
                g.get("method") == expected_method,
                g.get("logprob_order_used") == 0,
                g.get("tail_order_used") == 0,
                g.get("logprob_converged") is True,
                g.get("tail_converged") is True,
                g.get("logprob_max_refine_diff") == 0.0,
                g.get("tail_max_refine_diff") == 0.0,
                g.get("logprob_terminal_order") == 0,
                g.get("tail_terminal_order") == 0,
                g.get("logprob_terminal_max_refine_diff") == 0.0,
                g.get("tail_terminal_max_refine_diff") == 0.0,
                g.get("cross_order_used") == 0,
                g.get("cross_logprob_max_abs_diff") == 0.0,
                g.get("cross_tail_max_abs_diff") == 0.0,
                g.get("cross_max_abs_diff") == 0.0,
            ]
            arm_consistent = bool(all(req))
            arm_ok = bool(arm_consistent)
        else:
            lp_ord = g.get("logprob_order_used")
            tl_ord = g.get("tail_order_used")
            lp_diff = g.get("logprob_max_refine_diff")
            tl_diff = g.get("tail_max_refine_diff")
            numeric_ok = all(
                isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in (lp_diff, tl_diff,
                          g.get("logprob_terminal_max_refine_diff"),
                          g.get("tail_terminal_max_refine_diff"),
                          g.get("cross_logprob_max_abs_diff"),
                          g.get("cross_tail_max_abs_diff"),
                          g.get("cross_max_abs_diff"))
            )
            req = [
                g.get("method") == expected_method,
                lp_ord in GH_ORDERS and int(lp_ord) <= GH_ORDER_MAX,
                tl_ord in GH_ORDERS and int(tl_ord) <= GH_ORDER_MAX,
                g.get("logprob_terminal_order") == GH_ORDER_MAX,
                g.get("tail_terminal_order") == GH_ORDER_MAX,
                g.get("cross_order_used") == max(int(lp_ord), int(tl_ord)),
                numeric_ok,
                bool(g.get("logprob_converged"))
                == bool(float(lp_diff) <= tol_lp),
                bool(g.get("tail_converged"))
                == bool(float(tl_diff) <= tol_tail),
                g.get("cross_max_abs_diff")
                == max(float(g.get("cross_logprob_max_abs_diff")),
                       float(g.get("cross_tail_max_abs_diff"))),
            ]
            arm_consistent = bool(all(req))
            arm_ok = bool(
                arm_consistent
                and bool(g.get("logprob_converged"))
                and bool(g.get("tail_converged"))
                and float(lp_diff) <= tol_lp
                and float(tl_diff) <= tol_tail
            )
        if not arm_consistent:
            consistent = False
        per_arm[arm] = {"ok": arm_ok, "consistent": arm_consistent}
    gate_ok = bool(consistent and all(v["ok"] for v in per_arm.values()))
    return gate_ok, {"consistent": consistent, "per_arm": per_arm}


def _quad_recompute(quad: dict) -> tuple[bool, bool, dict]:
    consistent = True
    if quad.get("n_worst_requested") != QUAD_NWORST:
        consistent = False
    if quad.get("tol") != QUAD_TOL:
        consistent = False
    arms = quad.get("arms", {})
    if set(arms.keys()) != set(ARMS):
        consistent = False
    checked = []
    arm_pass_all = True
    max_lp = 0.0
    max_tail = 0.0
    for arm in ARMS:
        rec = arms.get(arm)
        if not isinstance(rec, dict):
            consistent = False
            arm_pass_all = False
            continue
        if arm in ("S0", "S1"):
            ok = bool(
                rec.get("checked") is False
                and rec.get("pass") is True
                and rec.get("n_logprob_points") == 0
                and rec.get("n_tail_points") == 0
                and rec.get("max_logprob_abs_diff") == 0.0
                and rec.get("max_tail_abs_diff") == 0.0
            )
            if not ok:
                consistent = False
            continue
        checked.append(arm)
        lp_diff = rec.get("max_logprob_abs_diff")
        tl_diff = rec.get("max_tail_abs_diff")
        finite = all(
            isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in (lp_diff, tl_diff)
        )
        n_ok = bool(
            rec.get("checked") is True
            and rec.get("n_logprob_points") == QUAD_NWORST
            and rec.get("n_tail_points") == QUAD_NWORST
        )
        pass_calc = bool(
            finite and float(lp_diff) <= QUAD_TOL and float(tl_diff) <= QUAD_TOL
        )
        if not n_ok or rec.get("pass") is not pass_calc:
            consistent = False
        if arm == "S4_uncal":
            s2 = arms.get("S2", {})
            if (
                rec.get("max_logprob_abs_diff") != s2.get("max_logprob_abs_diff")
                or rec.get("max_tail_abs_diff") != s2.get("max_tail_abs_diff")
            ):
                consistent = False
        max_lp = max(max_lp, float(lp_diff) if finite else 0.0)
        max_tail = max(max_tail, float(tl_diff) if finite else 0.0)
        arm_pass_all = arm_pass_all and pass_calc
    if checked != ["S2", "S3", "S4_uncal"]:
        consistent = False
    if quad.get("max_logprob_abs_diff") != max_lp:
        consistent = False
    if quad.get("max_tail_abs_diff") != max_tail:
        consistent = False
    if quad.get("max_abs_diff") != max(max_lp, max_tail):
        consistent = False
    if quad.get("n_checked_arms") != len(checked):
        consistent = False
    gate_calc = bool(
        consistent and arm_pass_all and quad.get("pass") is True
    )
    if quad.get("pass") is not arm_pass_all:
        consistent = False
    return bool(gate_calc), bool(consistent), {
        "max_logprob_abs_diff": max_lp,
        "max_tail_abs_diff": max_tail,
        "max_abs_diff": max(max_lp, max_tail),
        "arm_pass_all": arm_pass_all,
    }


def _tail_recompute(doc: dict) -> tuple[bool, bool, bool, dict]:
    tail_summary = doc.get("tail_summary", {})
    gh = doc.get("gh", {})
    quad = doc.get("quad_crosscheck", {})
    consistent = True
    valid_ok = True
    quad_tail_ok = True
    if set(tail_summary.keys()) != set(ARMS):
        consistent = False
    for arm in ARMS:
        rec = tail_summary.get(arm)
        if not isinstance(rec, dict):
            consistent = False
            valid_ok = False
            continue
        tmin = rec.get("tail_prob_min")
        tmax = rec.get("tail_prob_max")
        viol = rec.get("tail_max_monotone_violation")
        means = rec.get("tail_prob_mean_by_threshold")
        finite = all(
            isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in (tmin, tmax, viol)
        ) and isinstance(means, list) and len(means) == len(TAIL_THRESHOLDS) and all(
            isinstance(x, (int, float)) and math.isfinite(float(x)) for x in means
        )
        if not finite:
            consistent = False
            valid_ok = False
            continue
        in_unit = bool(
            float(tmin) >= -TAIL_UNIT_TOL and float(tmax) <= 1.0 + TAIL_UNIT_TOL
        )
        monotone = bool(float(viol) <= TAIL_UNIT_TOL)
        req = [
            rec.get("tail_finite") is True,
            rec.get("tail_in_unit_interval") is in_unit,
            rec.get("tail_monotone_ok") is monotone,
            all(-TAIL_UNIT_TOL <= float(x) <= 1.0 + TAIL_UNIT_TOL for x in means),
        ]
        g = gh.get(arm, {})
        req += [
            rec.get("tail_order_used") == g.get("tail_order_used"),
            rec.get("tail_max_refine_diff") == g.get("tail_max_refine_diff"),
            rec.get("tail_converged") == g.get("tail_converged"),
        ]
        if not all(req):
            consistent = False
        valid_ok = valid_ok and bool(
            rec.get("tail_finite") is True and in_unit and monotone
        )
    qarms = quad.get("arms", {})
    for arm in ("S2", "S3", "S4_uncal"):
        rec = qarms.get(arm, {})
        diff = rec.get("max_tail_abs_diff")
        finite = isinstance(diff, (int, float)) and math.isfinite(float(diff))
        if not finite:
            consistent = False
            quad_tail_ok = False
            continue
        if float(diff) > QUAD_TOL:
            quad_tail_ok = False
    tail_gate = bool(consistent and valid_ok and quad_tail_ok)
    return tail_gate, bool(valid_ok), bool(quad_tail_ok), {
        "consistent": consistent,
    }


def _moments_recompute(doc: dict) -> tuple[bool, bool, dict]:
    moments = doc.get("moments", {})
    meanp = doc.get("mean_preserve", {})
    consistent = True
    if moments.get("moment_tol") != MOMENT_TOL:
        consistent = False
    if moments.get("moment_orders") != list(MOMENT_ORDERS):
        consistent = False
    arms = moments.get("arms", {})
    if set(arms.keys()) != set(ARMS):
        consistent = False
    all_pass = True
    max_scaled = 0.0
    for arm in ARMS:
        rec = arms.get(arm)
        if not isinstance(rec, dict):
            consistent = False
            all_pass = False
            continue
        orders = rec.get("orders", {})
        if set(orders.keys()) != {str(o) for o in MOMENT_ORDERS}:
            consistent = False
        arm_pass = True
        arm_max_mean = 0.0
        arm_max_var = 0.0
        arm_max_scaled = 0.0
        expected_method = (
            "exact_poisson" if arm == "S0"
            else "exact_nb_closed_form" if arm == "S1"
            else "stable_gh_nodes_orders_256_512_1024"
        )
        if rec.get("method") != expected_method:
            consistent = False
        for order in MOMENT_ORDERS:
            orec = orders.get(str(order))
            if not isinstance(orec, dict):
                consistent = False
                arm_pass = False
                continue
            vals = [
                orec.get("mean_abs_err"), orec.get("mean_scaled_err"),
                orec.get("mean_rel_err"), orec.get("var_abs_err"),
                orec.get("var_scaled_err"), orec.get("var_rel_err"),
            ]
            finite = all(
                isinstance(v, (int, float)) and math.isfinite(float(v))
                and float(v) >= 0.0 for v in vals
            )
            if not finite:
                consistent = False
                arm_pass = False
                continue
            ok = bool(
                float(orec["mean_scaled_err"]) <= MOMENT_TOL
                and float(orec["var_scaled_err"]) <= MOMENT_TOL
            )
            if orec.get("pass") is not ok:
                consistent = False
            arm_pass = arm_pass and ok
            arm_max_mean = max(arm_max_mean, float(orec["mean_abs_err"]))
            arm_max_var = max(arm_max_var, float(orec["var_abs_err"]))
            arm_max_scaled = max(
                arm_max_scaled,
                float(orec["mean_scaled_err"]), float(orec["var_scaled_err"]),
            )
        if rec.get("pass") is not bool(arm_pass):
            consistent = False
        if not _approx_equal(rec.get("mean_abs_err"), arm_max_mean, 1e-12):
            consistent = False
        if not _approx_equal(rec.get("var_abs_err"), arm_max_var, 1e-12):
            consistent = False
        if not _approx_equal(rec.get("mean_scaled_err"), arm_max_scaled, 1e-12):
            consistent = False
        if not _approx_equal(rec.get("var_scaled_err"), arm_max_scaled, 1e-12):
            consistent = False
        all_pass = all_pass and bool(arm_pass)
        max_scaled = max(max_scaled, arm_max_scaled)
    if not _approx_equal(moments.get("max_scaled_err"), max_scaled, 1e-12):
        consistent = False
    if moments.get("pass") is not bool(all_pass):
        consistent = False
    if meanp.get("tol") != MEAN_PRESERVE_TOL:
        consistent = False
    mvals = [meanp.get("max_abs_diff"), meanp.get("max_scaled_diff"), meanp.get("max_rel_diff")]
    mfin = all(
        isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0
        for v in mvals
    )
    if not mfin:
        consistent = False
        meanp_pass = False
    else:
        meanp_pass = bool(
            meanp.get("max_abs_diff") <= MEAN_PRESERVE_TOL
            and meanp.get("max_scaled_diff") <= MEAN_PRESERVE_TOL
            and meanp.get("max_rel_diff") <= MEAN_PRESERVE_TOL
        )
        if meanp.get("pass") is not meanp_pass:
            consistent = False
    gate = bool(consistent and all_pass and meanp_pass)
    return gate, bool(consistent), {
        "moments_pass": bool(all_pass),
        "mean_preserve_pass": bool(meanp_pass),
        "max_scaled_err": max_scaled,
    }


def _archive_recompute(doc: dict) -> tuple[bool, bool, dict]:
    consistent = True
    nll_a = doc.get("nll_adapted", {})
    nll_arch = doc.get("nll_archive", {})
    adiff = doc.get("archive_diff", {})
    cons = doc.get("archive_consistency", {})
    if set(nll_a.keys()) != set(ARMS) or set(nll_arch.keys()) != set(ARMS) or set(adiff.keys()) != set(ARMS):
        consistent = False
    max_all = 0.0
    all_pass = True
    for arm in ARMS:
        a = nll_a.get(arm, {})
        b = nll_arch.get(arm, {})
        d = adiff.get(arm, {})
        for scope in ("all", "h4", "h8"):
            va = a.get(scope)
            vb = b.get(scope)
            vd = d.get(scope)
            fin = all(
                isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in (va, vb, vd)
            )
            if not fin:
                consistent = False
                all_pass = False
                continue
            calc = abs(float(va) - float(vb))
            if not _approx_equal(vd, calc, 1e-12):
                consistent = False
        vals = [d.get("all"), d.get("h4"), d.get("h8"), d.get("max")]
        fin = all(
            isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0
            for v in vals
        )
        if not fin:
            consistent = False
            all_pass = False
            continue
        mx = max(float(d["all"]), float(d["h4"]), float(d["h8"]))
        if not _approx_equal(d.get("max"), mx, 1e-12):
            consistent = False
        p = bool(float(d["max"]) <= ARCHIVE_NLL_TOL)
        if d.get("pass") is not p:
            consistent = False
        all_pass = all_pass and p
        max_all = max(max_all, float(d["max"]))
    if cons.get("tol") != ARCHIVE_NLL_TOL:
        consistent = False
    if not _approx_equal(cons.get("max_abs_diff"), max_all, 1e-12):
        consistent = False
    cpass = bool(all_pass and max_all <= ARCHIVE_NLL_TOL)
    if cons.get("pass") is not cpass:
        consistent = False
    gate = bool(consistent and cpass)
    # contrasts consistency (reported only)
    contrasts = doc.get("contrasts", {})
    for scope in ("all", "h4", "h8"):
        cr = contrasts.get(scope, {})
        try:
            s0 = float(nll_a["S0"][scope])
            s1 = float(nll_a["S1"][scope])
            s2 = float(nll_a["S2"][scope])
            s3 = float(nll_a["S3"][scope])
        except Exception:
            consistent = False
            continue
        expected = {
            "S0_minus_S2": s0 - s2,
            "S1_minus_S2": s1 - s2,
            "S2_minus_S3": s2 - s3,
            "S0_minus_S1": s0 - s1,
        }
        for k, v in expected.items():
            if not _approx_equal(cr.get(k), v, 1e-12):
                consistent = False
    return gate, bool(consistent), {"archive_max_abs_diff": max_all}


def _repro_recompute(doc: dict) -> tuple[bool, bool, dict]:
    repro = doc.get("repro", {})
    data_checks = doc.get("data_checks", {})
    s3_meta = doc.get("s3_calibration", {})
    adiff = doc.get("archive_diff", {})
    consistent = True
    dec_diff = repro.get("decoder_max_abs_diff")
    dec_tol = repro.get("decoder_tol")
    if dec_tol != DECODER_REPRO_TOL:
        consistent = False
    dec_fin = isinstance(dec_diff, (int, float)) and math.isfinite(float(dec_diff))
    if not dec_fin:
        consistent = False
        dec_pass = False
    else:
        dec_pass = bool(float(dec_diff) <= DECODER_REPRO_TOL)
        if repro.get("decoder_pass") is not dec_pass:
            consistent = False
        for key in ("decoder_W_max_abs_diff", "decoder_a_max_abs_diff"):
            v = repro.get(key)
            if not (isinstance(v, (int, float)) and math.isfinite(float(v))):
                consistent = False
            elif float(v) > float(dec_diff) + 1e-15:
                consistent = False
        if not _approx_equal(
            dec_diff,
            max(float(repro.get("decoder_W_max_abs_diff", 0.0)),
                float(repro.get("decoder_a_max_abs_diff", 0.0))),
            1e-12,
        ):
            consistent = False
    s3 = repro.get("s3", {})
    adapted = s3.get("adapted")
    archived = s3.get("archived")
    grid = set(float(x) for x in S3_S_GRID)
    s3_struct = bool(
        isinstance(adapted, list) and isinstance(archived, list)
        and len(adapted) == len(K.PROBES) and len(archived) == len(K.PROBES)
        and all(isinstance(x, (int, float)) and float(x) in grid for x in adapted)
        and all(isinstance(x, (int, float)) and float(x) in grid for x in archived)
    )
    if not s3_struct:
        consistent = False
    else:
        match = bool(adapted == archived)
        if s3.get("match") is not match:
            consistent = False
        mad = float(np.max(np.abs(np.asarray(adapted, float) - np.asarray(archived, float))))
        if not _approx_equal(s3.get("max_abs_diff"), mad, 1e-12):
            consistent = False
    s3_meta_ok = bool(
        s3_meta.get("no_eval_window_data_used") is True
        and isinstance(s3_meta.get("s_selected_by_probe"), list)
        and len(s3_meta.get("s_selected_by_probe", [])) == len(K.PROBES)
        and [float(x) for x in s3_meta.get("s_selected_by_probe", [])]
        == [float(x) for x in adapted] if s3_struct else False
    )
    if not s3_meta_ok:
        # separate consistency issue; do not crash on structure
        if s3_struct:
            consistent = False
    expected_train = bool(
        max(S3_TRAIN_ORIGINS) + S3_TRAIN_HORIZON - 1 <= int(K.FIT_BINS) - 1
        and max(S3_TRAIN_ORIGINS) + S3_TRAIN_HORIZON - 1 < min(K.ORIGINS)
    )
    s3_train_decl = repro.get("s3_training_only")
    train_ok = bool(
        s3_train_decl is True
        and data_checks.get("s3_training_window_only") is True
        and s3_meta.get("no_eval_window_data_used") is True
        and expected_train
    )
    if s3_train_decl is not expected_train and s3_train_decl is not True:
        consistent = False
    if expected_train and s3_train_decl is not True:
        consistent = False
    try:
        s0_max = float(adiff["S0"]["max"])
        s1_max = float(adiff["S1"]["max"])
        s01_max = max(s0_max, s1_max)
    except Exception:
        consistent = False
        s01_max = 0.0
    s01_pass = bool(s01_max <= ARCHIVE_NLL_TOL)
    if repro.get("s0s1_archive_tol") != ARCHIVE_NLL_TOL:
        consistent = False
    if not _approx_equal(repro.get("s0s1_archive_max_diff"), s01_max, 1e-12):
        consistent = False
    if repro.get("s0s1_archive_pass") is not s01_pass:
        consistent = False
    pass_calc = bool(dec_pass and s3_train_decl is True and s01_pass and train_ok)
    if repro.get("pass") is not pass_calc:
        consistent = False
    gate = bool(consistent and pass_calc)
    return gate, bool(consistent), {
        "decoder_pass": dec_pass,
        "s3_training_only": bool(s3_train_decl is True),
        "s0s1_archive_pass": s01_pass,
        "pass_calc": pass_calc,
    }


def _gate_dict(proto_ok: bool, data_ok: bool, unit_ok: bool, gh_ok: bool,
               quad_ok: bool, tail_ok: bool, moment_ok: bool,
               repro_ok: bool, archive_ok: bool) -> dict:
    return {
        "D2-PROTO": bool(proto_ok),
        "D2-DATA": bool(data_ok),
        "D2-UNIT": bool(unit_ok),
        "D2-GH": bool(gh_ok),
        "D2-QUAD": bool(quad_ok),
        "D2-TAIL": bool(tail_ok),
        "D2-MOMENT": bool(moment_ok),
        "D2-REPRO": bool(repro_ok),
        "D2-ARCHIVE": bool(archive_ok),
    }


def _verdict(gates: dict) -> str:
    return "PASS" if all(bool(gates[g]) for g in GATES) else "FAIL"


# ---------------------------------------------------------------------------
# Cell execution
# ---------------------------------------------------------------------------
def _run_animal(proto: dict, animal: str) -> dict:
    t0 = time.time()
    proto_info = K.sha_check_protocol(proto)
    p0d_checks = _verify_proto(proto)
    bundle, old_info = _load_old_bundle(proto, animal)
    p0b = bundle["p0b"]
    p1_cell = bundle["p1_cell"]
    loaded = K.load_animal_counts(animal)
    Y = np.asarray(loaded["Yfull"], dtype=np.int64)
    hist_full = Y.astype(np.float64)
    data_checks, data_ok = _compute_data_checks(animal, Y, bundle)
    unit_checks = _unit_tail_checks()
    unit_ok = bool(unit_checks["ok"])

    par = p0b["params"]
    A = np.asarray(par["A"], dtype=np.float64)
    Q_calc = np.asarray(par["Q_calc"], dtype=np.float64)
    C_pool = np.asarray(par["C_pool"], dtype=np.float64)
    b_pool = np.asarray(par["b_pool"], dtype=np.float64)
    mu0 = np.asarray(par["mu0"], dtype=np.float64)
    V0 = np.asarray(par["V0"], dtype=np.float64)
    arch_W = np.asarray(par["decoder_W_plugin"], dtype=np.float64)
    arch_a = np.asarray(par["decoder_a_plugin"], dtype=np.float64)
    filter_params = {
        "A": A, "Q": Q_calc, "C": C_pool, "b": b_pool, "mu0": mu0, "V0": V0,
    }
    n_steps = int(max(K.ORIGINS))
    _, _, ms, Ps = p2c.filter_history_masked(
        hist_full[:, list(K.POOL)], filter_params, "poisson", float(K.DT), [],
        return_series=True, n_steps=n_steps,
    )
    ms = np.asarray(ms, dtype=np.float64)
    Ps = np.asarray(Ps, dtype=np.float64)
    plugin_dec = p2o.fit_probe_decoders(
        ms[:int(K.FIT_BINS)], hist_full[:int(K.FIT_BINS)], list(K.PROBES), float(K.DT)
    )
    plugin_a = np.asarray(plugin_dec["a"], dtype=np.float64)
    plugin_W = np.asarray(plugin_dec["W"], dtype=np.float64)
    dec_diff_W = float(np.max(np.abs(plugin_W - arch_W)))
    dec_diff_a = float(np.max(np.abs(plugin_a - arch_a)))
    decoder_max_diff = max(dec_diff_W, dec_diff_a)

    eta_eval, v_raw_eval = _forecast_from_filter(
        ms, Ps, A, Q_calc, plugin_W, plugin_a, tuple(K.ORIGINS), int(K.HORIZON)
    )
    v_eval = np.maximum(v_raw_eval, 0.0)
    obs_future = np.stack(
        [
            hist_full[int(r0):int(r0) + int(K.HORIZON), list(K.PROBES)]
            for r0 in K.ORIGINS
        ],
        axis=0,
    ).astype(np.float64)
    shape = obs_future.shape
    y_flat = obs_future.reshape(-1)
    log_mean_common = LOG_DT + eta_eval + 0.5 * v_eval
    mu_common = np.exp(np.clip(log_mean_common, -745.0, 700.0))

    # S3 scale calibration on the training window only.
    eta_train, v_raw_train = _forecast_from_filter(
        ms, Ps, A, Q_calc, plugin_W, plugin_a, S3_TRAIN_ORIGINS, S3_TRAIN_HORIZON
    )
    obs_train = np.stack(
        [
            [hist_full[int(r0) + hi, list(K.PROBES)] for hi in range(S3_TRAIN_HORIZON)]
            for r0 in S3_TRAIN_ORIGINS
        ],
        axis=0,
    ).astype(np.float64)
    s_list, s3_meta = _select_s3_scales_new(
        eta_train, np.maximum(v_raw_train, 0.0), obs_train
    )
    s3_meta["animal"] = animal
    s_vec = np.asarray(s_list, dtype=np.float64)
    arch_s = [float(x) for x in p0b["s3_calibration"]["s_selected_by_probe"]]
    s_repro_match = bool(s_list == arch_s)
    s_repro = {
        "adapted": [float(x) for x in s_list],
        "archived": [float(x) for x in arch_s],
        "match": s_repro_match,
        "max_abs_diff": float(
            np.max(np.abs(s_vec - np.asarray(arch_s, dtype=np.float64)))
        ),
    }

    arm_lp: dict[str, np.ndarray] = {}
    arm_tail: dict[str, np.ndarray] = {}
    gh_out: dict[str, dict] = {}
    arm_lm: dict[str, np.ndarray] = {}
    arm_v: dict[str, np.ndarray] = {}
    point_diff_lp: dict[str, np.ndarray] = {}
    point_diff_tail: dict[str, np.ndarray] = {}

    # S0: Poisson with moment-matched marginal mean.
    lp_s0 = _poisson_point_lp(mu_common.reshape(-1), y_flat)
    tail_s0 = _poisson_tail_matrix(mu_common.reshape(-1), TAIL_THRESHOLDS)
    arm_lp["S0"] = lp_s0
    arm_tail["S0"] = tail_s0
    arm_lm["S0"] = log_mean_common.reshape(-1)
    arm_v["S0"] = np.zeros(y_flat.size, dtype=np.float64)
    point_diff_lp["S0"] = np.zeros(y_flat.size, dtype=np.float64)
    point_diff_tail["S0"] = np.zeros(y_flat.size, dtype=np.float64)
    gh_out["S0"] = {
        "method": "exact_poisson",
        "logprob_order_used": 0,
        "logprob_max_refine_diff": 0.0,
        "logprob_converged": True,
        "logprob_terminal_order": 0,
        "logprob_terminal_max_refine_diff": 0.0,
        "tail_order_used": 0,
        "tail_max_refine_diff": 0.0,
        "tail_converged": True,
        "tail_terminal_order": 0,
        "tail_terminal_max_refine_diff": 0.0,
        "cross_order_used": 0,
        "cross_logprob_max_abs_diff": 0.0,
        "cross_tail_max_abs_diff": 0.0,
        "cross_max_abs_diff": 0.0,
    }

    # S1: closed-form NB moment match.
    v_flat = v_eval.reshape(-1)
    lp_s1 = _nb_lp_new(mu_common.reshape(-1), v_flat, y_flat)
    tail_s1 = _nb_tail_matrix(mu_common.reshape(-1), v_flat, TAIL_THRESHOLDS)
    arm_lp["S1"] = lp_s1
    arm_tail["S1"] = tail_s1
    arm_lm["S1"] = log_mean_common.reshape(-1)
    arm_v["S1"] = v_flat.copy()
    point_diff_lp["S1"] = np.zeros(y_flat.size, dtype=np.float64)
    point_diff_tail["S1"] = np.zeros(y_flat.size, dtype=np.float64)
    gh_out["S1"] = {
        "method": "exact_nb_closed_form",
        "logprob_order_used": 0,
        "logprob_max_refine_diff": 0.0,
        "logprob_converged": True,
        "logprob_terminal_order": 0,
        "logprob_terminal_max_refine_diff": 0.0,
        "tail_order_used": 0,
        "tail_max_refine_diff": 0.0,
        "tail_converged": True,
        "tail_terminal_order": 0,
        "tail_terminal_max_refine_diff": 0.0,
        "cross_order_used": 0,
        "cross_logprob_max_abs_diff": 0.0,
        "cross_tail_max_abs_diff": 0.0,
        "cross_max_abs_diff": 0.0,
    }

    # S2 / S4_uncal: Gaussian latent mixture, mean v=evaluation variance.
    lm_s2 = (LOG_DT + eta_eval).reshape(-1)
    v_s2 = v_flat.copy()
    res_s2 = _gh_adaptive_arm(
        lm_s2, v_s2, y_flat, TAIL_THRESHOLDS, GH_ORDERS, GH_LP_TOL, GH_TAIL_TOL
    )
    lp_s2 = np.maximum(res_s2["value_lp"], LOG_NLL_FLOOR)
    tail_s2 = res_s2["value_tail"]
    s2_gh = {
        "method": "adaptive_gh",
        "logprob_order_used": int(res_s2["logprob_order_used"]),
        "logprob_max_refine_diff": float(res_s2["logprob_max_refine_diff"]),
        "logprob_converged": bool(res_s2["logprob_converged"]),
        "logprob_terminal_order": int(res_s2["logprob_terminal_order"]),
        "logprob_terminal_max_refine_diff": float(
            res_s2["logprob_terminal_max_refine_diff"]
        ),
        "tail_order_used": int(res_s2["tail_order_used"]),
        "tail_max_refine_diff": float(res_s2["tail_max_refine_diff"]),
        "tail_converged": bool(res_s2["tail_converged"]),
        "tail_terminal_order": int(res_s2["tail_terminal_order"]),
        "tail_terminal_max_refine_diff": float(
            res_s2["tail_terminal_max_refine_diff"]
        ),
        "cross_order_used": int(res_s2["cross_order_used"]),
        "cross_logprob_max_abs_diff": float(
            res_s2["cross_logprob_max_abs_diff"]
        ),
        "cross_tail_max_abs_diff": float(res_s2["cross_tail_max_abs_diff"]),
        "cross_max_abs_diff": float(res_s2["cross_max_abs_diff"]),
    }
    for arm in ("S2", "S4_uncal"):
        arm_lp[arm] = lp_s2
        arm_tail[arm] = tail_s2
        arm_lm[arm] = lm_s2
        arm_v[arm] = v_s2
        point_diff_lp[arm] = res_s2["point_diff_lp"]
        point_diff_tail[arm] = res_s2["point_diff_tail"]
        gh_out[arm] = json.loads(json.dumps(s2_gh))

    # S3 / S4: mean-preserving variance scaling s_i.
    lm_s3_arr = LOG_DT + eta_eval - 0.5 * (s_vec[None, None, :] - 1.0) * v_eval
    v_s3_arr = s_vec[None, None, :] * v_eval
    lm_s3 = lm_s3_arr.reshape(-1)
    v_s3 = v_s3_arr.reshape(-1)
    res_s3 = _gh_adaptive_arm(
        lm_s3, v_s3, y_flat, TAIL_THRESHOLDS, GH_ORDERS, GH_LP_TOL, GH_TAIL_TOL
    )
    lp_s3 = np.maximum(res_s3["value_lp"], LOG_NLL_FLOOR)
    tail_s3 = res_s3["value_tail"]
    s3_gh = {
        "method": "adaptive_gh",
        "logprob_order_used": int(res_s3["logprob_order_used"]),
        "logprob_max_refine_diff": float(res_s3["logprob_max_refine_diff"]),
        "logprob_converged": bool(res_s3["logprob_converged"]),
        "logprob_terminal_order": int(res_s3["logprob_terminal_order"]),
        "logprob_terminal_max_refine_diff": float(
            res_s3["logprob_terminal_max_refine_diff"]
        ),
        "tail_order_used": int(res_s3["tail_order_used"]),
        "tail_max_refine_diff": float(res_s3["tail_max_refine_diff"]),
        "tail_converged": bool(res_s3["tail_converged"]),
        "tail_terminal_order": int(res_s3["tail_terminal_order"]),
        "tail_terminal_max_refine_diff": float(
            res_s3["tail_terminal_max_refine_diff"]
        ),
        "cross_order_used": int(res_s3["cross_order_used"]),
        "cross_logprob_max_abs_diff": float(
            res_s3["cross_logprob_max_abs_diff"]
        ),
        "cross_tail_max_abs_diff": float(res_s3["cross_tail_max_abs_diff"]),
        "cross_max_abs_diff": float(res_s3["cross_max_abs_diff"]),
    }
    arm_lp["S3"] = lp_s3
    arm_tail["S3"] = tail_s3
    arm_lm["S3"] = lm_s3
    arm_v["S3"] = v_s3
    point_diff_lp["S3"] = res_s3["point_diff_lp"]
    point_diff_tail["S3"] = res_s3["point_diff_tail"]
    gh_out["S3"] = json.loads(json.dumps(s3_gh))
    # S4 is the calibrated arm in the old P0-B archive; in this protocol the
    # audited arms list uses S4_uncal=S2 and we report S4 only if needed by
    # archived NLL lookups (the old P0-B cell contains S4 too).

    gh_pass, gh_detail = _gh_gate_report(gh_out)

    # NLL and archive comparison.
    nll_adapted: dict[str, dict] = {}
    nll_archive: dict[str, dict] = {}
    archive_diff: dict[str, dict] = {}
    archive_max = 0.0
    archive_ok = True
    for arm in ARMS:
        nll_adapted[arm] = _arm_nll(arm_lp[arm], shape)
        arch_arm = p0b["arms"][arm]
        nll_archive[arm] = {
            "all": float(arch_arm["all"]["nll_mean_over_origins"]),
            "h4": float(arch_arm["h4"]["nll_mean_over_origins"]),
            "h8": float(arch_arm["h8"]["nll_mean_over_origins"]),
        }
        d = {
            "all": abs(nll_adapted[arm]["all"] - nll_archive[arm]["all"]),
            "h4": abs(nll_adapted[arm]["h4"] - nll_archive[arm]["h4"]),
            "h8": abs(nll_adapted[arm]["h8"] - nll_archive[arm]["h8"]),
        }
        d["max"] = float(max(d["all"], d["h4"], d["h8"]))
        d["pass"] = bool(d["max"] <= ARCHIVE_NLL_TOL)
        archive_diff[arm] = d
        archive_max = max(archive_max, d["max"])
        archive_ok = archive_ok and d["pass"]
    archive_consistency = {
        "tol": ARCHIVE_NLL_TOL,
        "max_abs_diff": float(archive_max),
        "pass": bool(archive_ok),
    }
    contrasts = {}
    for scope in ("all", "h4", "h8"):
        contrasts[scope] = {
            "S0_minus_S2": float(nll_adapted["S0"][scope] - nll_adapted["S2"][scope]),
            "S1_minus_S2": float(nll_adapted["S1"][scope] - nll_adapted["S2"][scope]),
            "S2_minus_S3": float(nll_adapted["S2"][scope] - nll_adapted["S3"][scope]),
            "S0_minus_S1": float(nll_adapted["S0"][scope] - nll_adapted["S1"][scope]),
        }

    # Tail validity, upper-tail direction, and independent quad agreement.
    tail_summary = {}
    tail_valid_ok = True
    for arm in ARMS:
        tv = np.asarray(arm_tail[arm], dtype=np.float64)
        finite = bool(np.isfinite(tv).all())
        tmin = float(np.min(tv))
        tmax = float(np.max(tv))
        in_unit = bool(tmin >= -TAIL_UNIT_TOL and tmax <= 1.0 + TAIL_UNIT_TOL)
        if tv.shape[1] > 1:
            violation = float(np.max(tv[:, 1:] - tv[:, :-1]))
            violation = max(0.0, violation)
        else:
            violation = 0.0
        monotone = bool(violation <= TAIL_UNIT_TOL)
        gh_arm = gh_out[arm]
        tail_summary[arm] = {
            "tail_prob_mean_by_threshold": [float(x) for x in np.mean(tv, axis=0)],
            "tail_prob_min": tmin,
            "tail_prob_max": tmax,
            "tail_finite": finite,
            "tail_in_unit_interval": in_unit,
            "tail_monotone_ok": monotone,
            "tail_max_monotone_violation": float(violation),
            "tail_order_used": int(gh_arm["tail_order_used"]),
            "tail_max_refine_diff": float(gh_arm["tail_max_refine_diff"]),
            "tail_converged": bool(gh_arm["tail_converged"]),
        }
        tail_valid_ok = tail_valid_ok and finite and in_unit and monotone

    # Independent scipy.integrate.quad crosscheck.
    quad_report: dict[str, dict] = {}
    quad_checked = ("S2", "S3", "S4_uncal")
    quad_arms_checked = 0
    quad_overall_ok = True
    quad_max_lp = 0.0
    quad_max_tail = 0.0
    for arm in ARMS:
        if arm in ("S0", "S1"):
            quad_report[arm] = {
                "method": gh_out[arm]["method"],
                "checked": False,
                "reason": "exact closed form arm, no GH integral",
                "n_logprob_points": 0,
                "n_tail_points": 0,
                "max_logprob_abs_diff": 0.0,
                "max_tail_abs_diff": 0.0,
                "pass": True,
            }
            continue
        if arm == "S4_uncal":
            base = quad_report["S2"]
            quad_report[arm] = {
                "checked": True,
                "n_logprob_points": int(base["n_logprob_points"]),
                "n_tail_points": int(base["n_tail_points"]),
                "max_logprob_abs_diff": float(base["max_logprob_abs_diff"]),
                "max_tail_abs_diff": float(base["max_tail_abs_diff"]),
                "logprob_selection": base["logprob_selection"],
                "tail_selection": base["tail_selection"],
                "reused_from": "S2",
                "pass": bool(base["pass"]),
            }
            quad_max_lp = max(quad_max_lp, float(base["max_logprob_abs_diff"]))
            quad_max_tail = max(quad_max_tail, float(base["max_tail_abs_diff"]))
            quad_overall_ok = quad_overall_ok and bool(base["pass"])
            quad_arms_checked += 1
            continue
        quad_arms_checked += 1
        lp_pdiff = np.asarray(point_diff_lp[arm], dtype=np.float64)
        tl_pdiff = np.asarray(point_diff_tail[arm], dtype=np.float64)
        nlp = min(QUAD_NWORST, lp_pdiff.size)
        ntail = min(QUAD_NWORST, tl_pdiff.size)
        idx_lp = np.argsort(-lp_pdiff, kind="mergesort")[:nlp]
        idx_tail = np.argsort(-tl_pdiff, kind="mergesort")[:ntail]
        lm_flat = arm_lm[arm]
        v_flat_arm = arm_v[arm]
        lp_val = arm_lp[arm]
        tail_val = arm_tail[arm]
        max_lp_err = 0.0
        for idx in idx_lp:
            ref = _quad_logprob_point(
                float(lm_flat[int(idx)]), float(v_flat_arm[int(idx)]),
                float(y_flat[int(idx)]),
            )
            max_lp_err = max(max_lp_err, abs(ref - float(lp_val[int(idx)])))
        max_tail_err = 0.0
        for idx in idx_tail:
            ref_t = _quad_tail_point(
                float(lm_flat[int(idx)]), float(v_flat_arm[int(idx)]),
                TAIL_THRESHOLDS,
            )
            max_tail_err = max(
                max_tail_err,
                float(np.max(np.abs(ref_t - tail_val[int(idx)]))),
            )
        qpass = bool(
            math.isfinite(max_lp_err) and math.isfinite(max_tail_err)
            and max_lp_err <= QUAD_TOL and max_tail_err <= QUAD_TOL
        )
        quad_report[arm] = {
            "checked": True,
            "n_logprob_points": int(nlp),
            "n_tail_points": int(ntail),
            "max_logprob_abs_diff": float(max_lp_err),
            "max_tail_abs_diff": float(max_tail_err),
            "logprob_selection": "top_abs_refine_diff_at_selected_order",
            "tail_selection": "top_max_threshold_abs_refine_diff_at_selected_order",
            "pass": qpass,
        }
        quad_max_lp = max(quad_max_lp, float(max_lp_err))
        quad_max_tail = max(quad_max_tail, float(max_tail_err))
        quad_overall_ok = quad_overall_ok and qpass
    quad_ok = bool(
        quad_overall_ok and quad_arms_checked == len(quad_checked)
        and quad_max_lp <= QUAD_TOL and quad_max_tail <= QUAD_TOL
    )
    quad_doc = {
        "n_worst_requested": int(QUAD_NWORST),
        "tol": float(QUAD_TOL),
        "arms": quad_report,
        "n_checked_arms": int(quad_arms_checked),
        "max_logprob_abs_diff": float(quad_max_lp),
        "max_tail_abs_diff": float(quad_max_tail),
        "max_abs_diff": float(max(quad_max_lp, quad_max_tail)),
        "pass": bool(quad_ok),
    }
    tail_quad_ok = bool(quad_max_tail <= QUAD_TOL)
    tail_gate = bool(tail_valid_ok and tail_quad_ok)

    # Moments at stable GH orders 256/512/1024 vs analytic formulas.
    moments_arms: dict[str, dict] = {}
    max_moment_scaled = 0.0
    moments_all_pass = True
    for arm in ARMS:
        if arm == "S0":
            lm = arm_lm[arm]
            vv = arm_v[arm]
            mean_a = mu_common.reshape(-1).copy()
            var_a = mean_a.copy()
            method = "exact_poisson"
        elif arm == "S1":
            lm = arm_lm[arm]
            vv = arm_v[arm]
            mean_a = mu_common.reshape(-1).copy()
            var_a = mean_a + mean_a * mean_a * np.maximum(np.expm1(v_flat), 0.0)
            method = "exact_nb_closed_form"
        elif arm in ("S2", "S4_uncal"):
            lm = lm_s2
            vv = v_s2
            mean_a, var_a = _analytic_moments(lm, vv)
            method = "stable_gh_nodes_orders_256_512_1024"
        else:
            lm = lm_s3
            vv = v_s3
            mean_a, var_a = _analytic_moments(lm, vv)
            method = "stable_gh_nodes_orders_256_512_1024"
        orders_report = {}
        arm_max_mean = 0.0
        arm_max_var = 0.0
        arm_max_scaled = 0.0
        arm_pass = True
        for order in MOMENT_ORDERS:
            if arm in ("S0", "S1"):
                mean_n = mean_a.copy()
                var_n = var_a.copy()
            else:
                mean_n, var_n = _gh_moments_nodes(lm, vv, int(order))
            mean_abs = float(np.max(np.abs(mean_n - mean_a)))
            var_abs = float(np.max(np.abs(var_n - var_a)))
            mean_rel = float(
                np.max(np.abs(mean_n - mean_a) / np.maximum(np.abs(mean_a), 1e-12))
            )
            var_rel = float(
                np.max(np.abs(var_n - var_a) / np.maximum(np.abs(var_a), 1e-12))
            )
            mean_scaled = float(
                np.max(np.abs(mean_n - mean_a) / np.maximum(1.0, np.abs(mean_a)))
            )
            var_scaled = float(
                np.max(np.abs(var_n - var_a) / np.maximum(1.0, np.abs(var_a)))
            )
            finite_ok = bool(
                np.isfinite(mean_n).all() and np.isfinite(var_n).all()
                and math.isfinite(mean_abs) and math.isfinite(var_abs)
                and math.isfinite(mean_rel) and math.isfinite(var_rel)
                and math.isfinite(mean_scaled) and math.isfinite(var_scaled)
            )
            order_pass = bool(
                finite_ok and mean_scaled <= MOMENT_TOL and var_scaled <= MOMENT_TOL
            )
            orders_report[str(int(order))] = {
                "mean_abs_err": mean_abs,
                "mean_scaled_err": mean_scaled,
                "mean_rel_err": mean_rel,
                "var_abs_err": var_abs,
                "var_scaled_err": var_scaled,
                "var_rel_err": var_rel,
                "pass": order_pass,
            }
            arm_max_mean = max(arm_max_mean, mean_abs)
            arm_max_var = max(arm_max_var, var_abs)
            arm_max_scaled = max(arm_max_scaled, mean_scaled, var_scaled)
            arm_pass = arm_pass and order_pass
        moments_arms[arm] = {
            "method": method,
            "mean_abs_err": float(arm_max_mean),
            "mean_scaled_err": float(arm_max_scaled),
            "mean_rel_err": float(max(v["mean_rel_err"] for v in orders_report.values())),
            "var_abs_err": float(arm_max_var),
            "var_scaled_err": float(arm_max_scaled),
            "var_rel_err": float(max(v["var_rel_err"] for v in orders_report.values())),
            "orders": orders_report,
            "pass": bool(arm_pass),
        }
        max_moment_scaled = max(max_moment_scaled, arm_max_scaled)
        moments_all_pass = moments_all_pass and arm_pass
    moments_doc = {
        "moment_tol": float(MOMENT_TOL),
        "moment_orders": [int(o) for o in MOMENT_ORDERS],
        "arms": moments_arms,
        "max_scaled_err": float(max_moment_scaled),
        "pass": bool(moments_all_pass),
    }
    # S3 mean preservation vs S2.
    mean_s2 = np.exp(np.clip(LOG_DT + eta_eval + 0.5 * v_eval, -745.0, 700.0)).reshape(-1)
    mean_s3 = np.exp(np.clip(lm_s3_arr + 0.5 * v_s3_arr, -745.0, 700.0)).reshape(-1)
    meanp_abs = float(np.max(np.abs(mean_s3 - mean_s2)))
    meanp_scaled = float(
        np.max(np.abs(mean_s3 - mean_s2) / np.maximum(1.0, np.abs(mean_s2)))
    )
    meanp_rel = float(
        np.max(np.abs(mean_s3 - mean_s2) / np.maximum(np.abs(mean_s2), 1e-12))
    )
    meanp_ok = bool(
        math.isfinite(meanp_abs) and math.isfinite(meanp_scaled)
        and math.isfinite(meanp_rel)
        and meanp_abs <= MEAN_PRESERVE_TOL
        and meanp_scaled <= MEAN_PRESERVE_TOL
        and meanp_rel <= MEAN_PRESERVE_TOL
    )
    mean_preserve_doc = {
        "tol": float(MEAN_PRESERVE_TOL),
        "max_abs_diff": float(meanp_abs),
        "max_scaled_diff": float(meanp_scaled),
        "max_rel_diff": float(meanp_rel),
        "pass": bool(meanp_ok),
    }
    moment_gate = bool(moments_all_pass and meanp_ok)

    s0s1_archive_max = max(archive_diff["S0"]["max"], archive_diff["S1"]["max"])
    s0s1_archive_pass = bool(s0s1_archive_max <= ARCHIVE_NLL_TOL)
    decoder_pass = bool(decoder_max_diff <= DECODER_REPRO_TOL)
    s3_training_only = bool(
        data_checks["s3_training_window_only"] is True
        and s3_meta["no_eval_window_data_used"] is True
    )
    repro_doc = {
        "decoder_W_max_abs_diff": float(dec_diff_W),
        "decoder_a_max_abs_diff": float(dec_diff_a),
        "decoder_max_abs_diff": float(decoder_max_diff),
        "decoder_tol": float(DECODER_REPRO_TOL),
        "decoder_pass": decoder_pass,
        "s3": s_repro,
        "s3_training_only": s3_training_only,
        "s0s1_archive_max_diff": float(s0s1_archive_max),
        "s0s1_archive_tol": float(ARCHIVE_NLL_TOL),
        "s0s1_archive_pass": s0s1_archive_pass,
        "filter_n_steps": int(n_steps),
        "pass": bool(decoder_pass and s3_training_only and s0s1_archive_pass),
    }
    repro_gate = bool(repro_doc["pass"])

    proto_ok = bool(
        proto_info.get("ok") is True
        and all(bool(v) for v in p0d_checks.values())
        and old_info.get("readonly_ok") is True
    )
    gates = _gate_dict(
        proto_ok, data_ok, unit_ok, gh_pass, quad_ok, tail_gate,
        moment_gate, repro_gate, archive_ok,
    )
    verdict = _verdict(gates)

    cell = _base_doc(CELL_SCHEMA)
    cell.update({
        "key": animal,
        "animal": animal,
        "priority_animal": bool(animal in K.PRIORITY_ANIMALS),
        "design_doc": proto_info.get("design_doc", ""),
        "design_sha256": proto_info.get("design_sha256", ""),
        "protocol_path": K.PROTOCOL_PATH,
        "protocol_sha256": proto_info.get("protocol_sha256", ""),
        "protocol_info": proto_info,
        "p0d_v2_protocol_checks": p0d_checks,
        "thresholds": _thresholds(),
        "archives": {
            "p0b_cell_path": bundle["p0b_path"],
            "p0b_cell_sha256": old_info["p0b_cell_sha256"],
            "p0b_params_sha256": str(p0b.get("params_sha256", "")),
            "p1_cell_path": bundle["p1_path"],
            "p1_cell_sha256": old_info["p1_cell_sha256"],
            "p1_model_full": {
                "seed": int(p1_cell.get("model_full", {}).get("seed", 0)),
                "em_iterations": int(
                    p1_cell.get("model_full", {}).get("em_iterations", 0)
                ),
                "fit_loglik_laplace": float(
                    p1_cell.get("model_full", {}).get("fit_loglik_laplace", 0.0)
                ),
            },
        },
        "old_p0d_readonly": old_info,
        "data_checks": data_checks,
        "data_ok": bool(data_ok),
        "unit_checks": unit_checks,
        "repro": repro_doc,
        "s3_calibration": s3_meta,
        "nll_adapted": nll_adapted,
        "nll_archive": nll_archive,
        "archive_diff": archive_diff,
        "contrasts": contrasts,
        "gh": gh_out,
        "gh_pass": bool(gh_pass),
        "tail_summary": tail_summary,
        "tail_validity_ok": bool(tail_valid_ok),
        "tail_quad_ok": bool(tail_quad_ok),
        "tail_pass": bool(tail_gate),
        "quad_crosscheck": quad_doc,
        "moments": moments_doc,
        "mean_preserve": mean_preserve_doc,
        "archive_consistency": archive_consistency,
        "checks": {
            "gates": gates,
            "verdict": verdict,
            "all_gates_true": bool(all(gates.values())),
            "proto_ok": bool(proto_ok),
            "data_ok": bool(data_ok),
            "unit_ok": bool(unit_ok),
            "gh_pass": bool(gh_pass),
            "gh_consistent": bool(gh_detail["consistent"]),
            "quad_pass": bool(quad_ok),
            "tail_pass": bool(tail_gate),
            "tail_validity_ok": bool(tail_valid_ok),
            "tail_quad_ok": bool(tail_quad_ok),
            "moments_pass": bool(moments_all_pass),
            "mean_preserve_pass": bool(meanp_ok),
            "moment_gate": bool(moment_gate),
            "repro_pass": bool(repro_gate),
            "archive_pass": bool(archive_ok),
        },
        "created_utc": _utc_now(),
        "seconds": float(time.time() - t0),
    })
    native = K.json_native(cell)
    native["all_finite"] = bool(_all_finite_strict(native))
    return native


# ---------------------------------------------------------------------------
# Cell validation
# ---------------------------------------------------------------------------
def _validate_cell(doc: dict, proto: dict) -> dict:
    errors: list[str] = []
    checks: dict[str, bool] = {}

    def expect(cond: bool, msg: str) -> None:
        if not bool(cond):
            errors.append(msg)

    expect(isinstance(doc, dict), "cell must be object")
    if not isinstance(doc, dict):
        return {"pass": False, "checks": {}, "errors": errors}
    expect(doc.get("schema") == CELL_SCHEMA, "schema mismatch")
    expect(doc.get("scored") is False, "scored must be false")
    expect(doc.get("promotion") == "none", "promotion must be none")
    expect(doc.get("real_panel_joint_fit_authorized") is False, "joint hold authorized")
    expect(doc.get("real_panel_joint_fit_executed") is False, "joint hold executed")
    expect(_all_finite_strict(doc), "non-finite or null in cell")
    expect(doc.get("all_finite") is True, "all_finite false")
    expect(doc.get("thresholds") == _thresholds(), "thresholds mismatch")
    animal = doc.get("animal")
    expect(animal in K.ANIMALS and doc.get("key") == animal, "animal/key invalid")

    proto_info = K.sha_check_protocol(proto)
    p0d_checks = _verify_proto(proto)
    expect(proto_info.get("ok") is True, "protocol sha check failed")
    expect(all(p0d_checks.values()), "p0d_v2 protocol checks failed")
    expect(doc.get("protocol_sha256") == proto_info.get("protocol_sha256"),
           "protocol sha field mismatch")
    expect(doc.get("design_sha256") == proto_info.get("design_sha256"),
           "design sha field mismatch")
    expect(doc.get("protocol_info", {}).get("ok") == proto_info.get("ok"),
           "protocol info ok mismatch")
    expect(doc.get("protocol_info", {}).get("checks") == proto_info.get("checks"),
           "protocol info checks mismatch")
    expect(doc.get("p0d_v2_protocol_checks") == p0d_checks,
           "p0d_v2 protocol checks mismatch")

    old_info_fresh = None
    p0b = None
    p1_cell = None
    if animal in K.ANIMALS:
        try:
            bundle, old_info_fresh = _load_old_bundle(proto, animal)
            p0b = bundle["p0b"]
            p1_cell = bundle["p1_cell"]
        except Exception as exc:  # noqa: BLE001
            expect(False, f"old bundle load failed: {exc}")
    if old_info_fresh is not None:
        expect(doc.get("old_p0d_readonly") == old_info_fresh,
               "old_p0d_readonly mismatch")
        expect(old_info_fresh.get("readonly_ok") is True,
               "old archives not read-only consistent")
        expect(
            doc.get("archives", {}).get("p0b_cell_sha256") == old_info_fresh["p0b_cell_sha256"]
            and doc.get("archives", {}).get("p1_cell_sha256") == old_info_fresh["p1_cell_sha256"],
            "archives sha mismatch",
        )
        if p1_cell is not None:
            mf = p1_cell.get("model_full", {})
            expect(
                doc.get("archives", {}).get("p1_model_full") == {
                    "seed": int(mf.get("seed", 0)),
                    "em_iterations": int(mf.get("em_iterations", 0)),
                    "fit_loglik_laplace": float(mf.get("fit_loglik_laplace", 0.0)),
                },
                "p1 model_full mismatch",
            )
        if p0b is not None:
            expect(
                doc.get("archives", {}).get("p0b_params_sha256")
                == str(p0b.get("params_sha256", "")),
                "p0b params sha mismatch",
            )

    # Data checks (recompute from current cache and old cells).
    data_ok_fresh = False
    if animal in K.ANIMALS and p0b is not None and p1_cell is not None and old_info_fresh is not None:
        try:
            loaded = K.load_animal_counts(animal)
            Y = np.asarray(loaded["Yfull"], dtype=np.int64)
            bundle_for_data, _ = _load_old_bundle(proto, animal)
            fresh_data, data_ok_fresh = _compute_data_checks(animal, Y, bundle_for_data)
            expect(doc.get("data_checks") == fresh_data, "data_checks mismatch")
            expect(doc.get("data_ok") is data_ok_fresh, "data_ok mismatch")
            expect(data_ok_fresh is True, "data checks not all true")
        except Exception as exc:  # noqa: BLE001
            expect(False, f"data check recompute failed: {exc}")
    checks["data"] = bool(data_ok_fresh)

    unit_fresh = _unit_tail_checks()
    expect(doc.get("unit_checks", {}).get("ok") is unit_fresh["ok"],
           "unit ok mismatch")
    expect(doc.get("unit_checks", {}).get("monotone_ok") is unit_fresh["monotone_ok"],
           "unit monotone mismatch")
    expect(doc.get("unit_checks", {}).get("finite_ok") is unit_fresh["finite_ok"],
           "unit finite mismatch")
    expect(
        _approx_equal(
            doc.get("unit_checks", {}).get("max_abs_diff"),
            unit_fresh["max_abs_diff"], 1e-14,
        ),
        "unit max diff mismatch",
    )
    expect(_approx_equal(
        doc.get("unit_checks", {}).get("poisson_max_abs_diff"),
        unit_fresh["poisson_max_abs_diff"], 1e-14,
    ), "unit poisson max diff mismatch")
    expect(_approx_equal(
        doc.get("unit_checks", {}).get("nb_max_abs_diff"),
        unit_fresh["nb_max_abs_diff"], 1e-14,
    ), "unit nb max diff mismatch")
    expect(doc.get("unit_checks", {}).get("poisson_cases") == unit_fresh["poisson_cases"],
           "unit poisson cases mismatch")
    expect(doc.get("unit_checks", {}).get("nb_cases") == unit_fresh["nb_cases"],
           "unit nb cases mismatch")
    unit_ok = bool(unit_fresh["ok"])

    gh = doc.get("gh", {})
    gh_pass_fresh, gh_detail = _gh_gate_report(gh)
    expect(gh_detail["consistent"], "gh report inconsistent")
    expect(doc.get("gh_pass") is gh_pass_fresh, "gh_pass mismatch")
    expect(_approx_equal(gh.get("S4_uncal"), gh.get("S2"), 0.0),
           "S4_uncal must equal S2 definition")

    quad = doc.get("quad_crosscheck", {})
    quad_gate_fresh, quad_consistent, quad_detail = _quad_recompute(quad)
    expect(quad_consistent, "quad report inconsistent")
    expect(doc.get("checks", {}).get("quad_pass") is quad_gate_fresh,
           "quad_pass mismatch")

    tail_gate_fresh, tail_valid_fresh, tail_quad_fresh, tail_detail = _tail_recompute(doc)
    expect(tail_detail["consistent"], "tail report inconsistent")
    expect(doc.get("tail_validity_ok") is tail_valid_fresh,
           "tail_validity_ok mismatch")
    expect(doc.get("tail_quad_ok") is tail_quad_fresh, "tail_quad_ok mismatch")
    expect(doc.get("tail_pass") is tail_gate_fresh, "tail_pass mismatch")

    moment_gate_fresh, moment_consistent, moment_detail = _moments_recompute(doc)
    expect(moment_consistent, "moments report inconsistent")
    expect(doc.get("checks", {}).get("moments_pass") is moment_detail["moments_pass"],
           "moments_pass mismatch")
    expect(doc.get("checks", {}).get("mean_preserve_pass") is moment_detail["mean_preserve_pass"],
           "mean_preserve_pass mismatch")

    # Verify S3 calibration structure / training-only and selection consistency.
    s3_meta = doc.get("s3_calibration", {})
    try:
        expect(s3_meta.get("animal") == animal, "s3 animal mismatch")
        expect(s3_meta.get("no_eval_window_data_used") is True, "s3 used eval window")
        expect(s3_meta.get("train_horizon") == S3_TRAIN_HORIZON,
               "s3 train horizon mismatch")
        expect(s3_meta.get("train_origins") == list(S3_TRAIN_ORIGINS),
               "s3 train origins mismatch")
        expect(s3_meta.get("s_grid") == list(S3_S_GRID),
               "s3 grid mismatch")
        expect(s3_meta.get("tie_tol") == S3_TIE_TOL, "s3 tie tol mismatch")
        per_probe = s3_meta.get("per_probe", {})
        expect(set(per_probe.keys()) == {str(p) for p in K.PROBES},
               "s3 per_probe keys mismatch")
        selected = []
        for probe in K.PROBES:
            rec = per_probe.get(str(probe), {})
            nlls = rec.get("train_nll_by_s")
            ok_nlls = bool(
                isinstance(nlls, list) and len(nlls) == len(S3_S_GRID)
                and all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in nlls)
            )
            expect(ok_nlls, f"s3 nll grid invalid probe {probe}")
            s_sel = rec.get("s_selected")
            idx = rec.get("selected_grid_index")
            expect(s_sel in S3_S_GRID and isinstance(idx, int)
                   and 0 <= idx < len(S3_S_GRID)
                   and S3_S_GRID[idx] == s_sel,
                   f"s3 selection invalid probe {probe}")
            if ok_nlls and isinstance(idx, int):
                best_idx = 0
                best_val = float(nlls[0])
                for ii in range(1, len(nlls)):
                    if float(nlls[ii]) < best_val - S3_TIE_TOL:
                        best_val = float(nlls[ii])
                        best_idx = ii
                expect(idx == best_idx, f"s3 selected index mismatch probe {probe}")
                expect(_approx_equal(rec.get("train_nll_mean"), float(nlls[idx]), 1e-12),
                       f"s3 train nll mean mismatch probe {probe}")
            selected.append(float(s_sel) if s_sel in S3_S_GRID else 0.0)
        expect([float(x) for x in s3_meta.get("s_selected_by_probe", [])] == selected,
               "s3 selected list mismatch")
        expect(doc.get("repro", {}).get("s3", {}).get("adapted") == selected,
               "repro s3 adapted mismatch")
    except Exception as exc:  # noqa: BLE001
        expect(False, f"s3 calibration check failed: {exc}")

    repro_gate_fresh, repro_consistent, repro_detail = _repro_recompute(doc)
    expect(repro_consistent, "repro report inconsistent")
    expect(doc.get("checks", {}).get("repro_pass") is repro_gate_fresh,
           "repro_pass mismatch")

    archive_gate_fresh, archive_consistent, archive_detail = _archive_recompute(doc)
    expect(archive_consistent, "archive report inconsistent")
    expect(doc.get("checks", {}).get("archive_pass") is archive_gate_fresh,
           "archive_pass mismatch")

    proto_ok = bool(
        proto_info.get("ok") is True
        and all(bool(v) for v in p0d_checks.values())
        and old_info_fresh is not None
        and old_info_fresh.get("readonly_ok") is True
    )
    gates_fresh = _gate_dict(
        proto_ok, bool(data_ok_fresh), bool(unit_ok), bool(gh_pass_fresh),
        bool(quad_gate_fresh), bool(tail_gate_fresh), bool(moment_gate_fresh),
        bool(repro_gate_fresh), bool(archive_gate_fresh),
    )
    verdict_fresh = _verdict(gates_fresh)
    declared_gates = doc.get("checks", {}).get("gates", {})
    expect(declared_gates == gates_fresh, "gate recomputation mismatch")
    expect(doc.get("checks", {}).get("verdict") == verdict_fresh,
           "verdict recomputation mismatch")
    expect(doc.get("checks", {}).get("all_gates_true") is bool(all(gates_fresh.values())),
           "all_gates_true mismatch")
    expect(doc.get("checks", {}).get("proto_ok") is proto_ok, "proto_ok mismatch")
    expect(doc.get("checks", {}).get("unit_ok") is bool(unit_ok), "unit_ok mismatch")
    expect(doc.get("checks", {}).get("gh_pass") is gh_pass_fresh, "gh_pass checks mismatch")
    expect(doc.get("checks", {}).get("tail_pass") is tail_gate_fresh,
           "tail_pass checks mismatch")
    expect(doc.get("checks", {}).get("tail_validity_ok") is tail_valid_fresh,
           "tail_validity checks mismatch")
    expect(doc.get("checks", {}).get("tail_quad_ok") is tail_quad_fresh,
           "tail_quad checks mismatch")
    expect(doc.get("checks", {}).get("moment_gate") is moment_gate_fresh,
           "moment_gate mismatch")
    expect(doc.get("checks", {}).get("archive_pass") is archive_gate_fresh,
           "archive pass checks mismatch")

    checks.update({
        "schema": bool(doc.get("schema") == CELL_SCHEMA),
        "protocol": bool(proto_info.get("ok") is True and all(p0d_checks.values())),
        "old_readonly": bool(old_info_fresh is not None and old_info_fresh.get("readonly_ok") is True),
        "finite": bool(_all_finite_strict(doc) and doc.get("all_finite") is True),
        "gates_recomputed": bool(declared_gates == gates_fresh and doc.get("checks", {}).get("verdict") == verdict_fresh),
        "unit_consistent": bool(unit_ok is not None),
        "gh_consistent": bool(gh_detail["consistent"]),
        "quad_consistent": bool(quad_consistent),
        "tail_consistent": bool(tail_detail["consistent"]),
        "moment_consistent": bool(moment_consistent),
        "repro_consistent": bool(repro_consistent),
        "archive_consistent": bool(archive_consistent),
    })
    return {"pass": bool(len(errors) == 0), "checks": checks, "errors": errors}


# ---------------------------------------------------------------------------
# Aggregate / score
# ---------------------------------------------------------------------------
def _mean_scope(vals: dict, arm: str, scope: str) -> float:
    return float(np.mean([float(v["nll_adapted"][arm][scope]) for v in vals.values()]))


def _aggregate_vals(proto: dict) -> dict:
    proto_info = K.sha_check_protocol(proto)
    p0d_checks = _verify_proto(proto)
    animals = list(K.ANIMALS)
    cells = {}
    docs = {}
    for animal in animals:
        path = _cell_path(animal)
        if not os.path.exists(path):
            raise RuntimeError(f"missing cell: {path}")
        doc = K.load_json(path)
        docs[animal] = doc
        cells[animal] = {
            "path": path,
            "sha256": K.sha_file(path),
            "seconds": float(doc.get("seconds", 0.0)),
        }
    global_gates: dict[str, bool] = {}
    for gate in GATES:
        global_gates[gate] = bool(all(bool(docs[a].get("checks", {}).get("gates", {}).get(gate)) for a in animals))
    global_proto_ok = bool(
        proto_info.get("ok") is True
        and all(bool(v) for v in p0d_checks.values())
        and all(bool(docs[a].get("checks", {}).get("proto_ok")) for a in animals)
    )
    global_gates["D2-PROTO"] = bool(global_gates["D2-PROTO"] and global_proto_ok)
    verdict = _verdict(global_gates)

    cohort_nll_adapted = {
        arm: {scope: _mean_scope(docs, arm, scope) for scope in ("all", "h4", "h8")}
        for arm in ARMS
    }
    cohort_nll_archive = {
        arm: {
            scope: float(np.mean([
                float(docs[a]["nll_archive"][arm][scope]) for a in animals
            ]))
            for scope in ("all", "h4", "h8")
        }
        for arm in ARMS
    }
    contrasts_mean = {}
    for scope in ("all", "h4", "h8"):
        contrasts_mean[scope] = {
            "S0_minus_S2": float(cohort_nll_adapted["S0"][scope] - cohort_nll_adapted["S2"][scope]),
            "S1_minus_S2": float(cohort_nll_adapted["S1"][scope] - cohort_nll_adapted["S2"][scope]),
            "S2_minus_S3": float(cohort_nll_adapted["S2"][scope] - cohort_nll_adapted["S3"][scope]),
            "S0_minus_S1": float(cohort_nll_adapted["S0"][scope] - cohort_nll_adapted["S1"][scope]),
        }

    old_score = K.load_json(OLD_SCORE_PATH)
    old_val = K.load_json(OLD_VALIDATION_PATH)
    old_score_sha = K.sha_file(OLD_SCORE_PATH)
    old_val_sha = K.sha_file(OLD_VALIDATION_PATH)
    refs = proto.get("references", {})
    score_ref = str(refs.get("p0d_score", {}).get("sha256", "") or "")
    val_ref = str(refs.get("p0d_validation", {}).get("sha256", "") or "")
    score_sha_ok = bool(score_ref and old_score_sha == score_ref)
    val_sha_ok = bool(val_ref and old_val_sha == val_ref)
    old_score_cells_match = bool(all(
        old_score.get("cells", {}).get(a, {}).get("sha256")
        == K.sha_file(K.old_p0d_cell_path(a))
        for a in animals
    ))
    old_val_pass = bool(old_val.get("pass") is True)
    all_cell_readonly = bool(all(
        docs[a].get("old_p0d_readonly", {}).get("readonly_ok") is True
        for a in animals
    ))
    old_readonly = {
        "old_p0d_score_path": OLD_SCORE_PATH,
        "old_p0d_score_sha256": old_score_sha,
        "old_p0d_validation_path": OLD_VALIDATION_PATH,
        "old_p0d_validation_sha256": old_val_sha,
        "old_p0d_score_sha_matches_protocol": score_sha_ok,
        "old_p0d_validation_sha_matches_protocol": val_sha_ok,
        "old_p0d_score_verdict": str(old_score.get("verdict", "")),
        "old_p0d_score_gates": {
            str(k): bool(v) for k, v in old_score.get("gates", {}).items()
        },
        "old_p0d_validation_pass": old_val_pass,
        "old_p0d_score_cells_sha_match": old_score_cells_match,
        "cell_readonly_ok": all_cell_readonly,
        "old_p0d_verdict_unchanged": bool(
            score_sha_ok and val_sha_ok and old_val_pass
            and old_score_cells_match and all_cell_readonly
        ),
    }

    # Summary per animal (compact, deterministic).
    summary = {}
    for a in animals:
        doc = docs[a]
        gh = doc["gh"]
        quad = doc["quad_crosscheck"]
        tail = doc["tail_summary"]
        moments = doc["moments"]
        summary[a] = {
            "verdict": doc["checks"]["verdict"],
            "gates": doc["checks"]["gates"],
            "gh": {
                arm: {
                    "method": gh[arm]["method"],
                    "logprob_order_used": gh[arm]["logprob_order_used"],
                    "logprob_max_refine_diff": gh[arm]["logprob_max_refine_diff"],
                    "logprob_converged": gh[arm]["logprob_converged"],
                    "tail_order_used": gh[arm]["tail_order_used"],
                    "tail_max_refine_diff": gh[arm]["tail_max_refine_diff"],
                    "tail_converged": gh[arm]["tail_converged"],
                    "terminal_logprob_diff": gh[arm]["logprob_terminal_max_refine_diff"],
                    "terminal_tail_diff": gh[arm]["tail_terminal_max_refine_diff"],
                    "cross_max_abs_diff": gh[arm]["cross_max_abs_diff"],
                }
                for arm in ARMS
            },
            "quad": {
                "max_logprob_abs_diff": quad["max_logprob_abs_diff"],
                "max_tail_abs_diff": quad["max_tail_abs_diff"],
                "max_abs_diff": quad["max_abs_diff"],
                "pass": quad["pass"],
            },
            "tail": {
                arm: {
                    "tail_prob_min": tail[arm]["tail_prob_min"],
                    "tail_prob_max": tail[arm]["tail_prob_max"],
                    "tail_in_unit_interval": tail[arm]["tail_in_unit_interval"],
                    "tail_monotone_ok": tail[arm]["tail_monotone_ok"],
                    "tail_max_monotone_violation": tail[arm]["tail_max_monotone_violation"],
                    "tail_prob_mean_by_threshold": tail[arm]["tail_prob_mean_by_threshold"],
                }
                for arm in ARMS
            },
            "moments": {
                "max_scaled_err": moments["max_scaled_err"],
                "pass": moments["pass"],
                "mean_preserve": doc["mean_preserve"],
            },
            "archive_diff": {
                arm: {
                    "max": doc["archive_diff"][arm]["max"],
                    "pass": doc["archive_diff"][arm]["pass"],
                }
                for arm in ARMS
            },
            "archive_consistency": doc["archive_consistency"],
            "repro": {
                "decoder_max_abs_diff": doc["repro"]["decoder_max_abs_diff"],
                "decoder_pass": doc["repro"]["decoder_pass"],
                "s3_training_only": doc["repro"]["s3_training_only"],
                "s0s1_archive_max_diff": doc["repro"]["s0s1_archive_max_diff"],
                "s0s1_archive_pass": doc["repro"]["s0s1_archive_pass"],
                "s3_match": doc["repro"]["s3"]["match"],
            },
            "unit_max_abs_diff": doc["unit_checks"]["max_abs_diff"],
            "unit_ok": doc["unit_checks"]["ok"],
            "data_ok": doc["data_ok"],
            "all_finite": doc["all_finite"],
        }

    archive_max_by_arm = {
        arm: float(max(float(docs[a]["archive_diff"][arm]["max"]) for a in animals))
        for arm in ARMS
    }
    old_gh_observed = bool(all(doc["old_p0d_readonly"]["old_p0d_cell_gh_pass"] is False for doc in docs.values()))
    old_quad_observed = bool(all(doc["old_p0d_readonly"]["old_p0d_cell_quad_pass"] is False for doc in docs.values()))
    old_tail_observed = bool(all(doc["old_p0d_readonly"]["old_p0d_cell_tail_pass"] is False for doc in docs.values()))
    old_archive_observed = bool(all(doc["old_p0d_readonly"]["old_p0d_cell_archive_pass"] is False for doc in docs.values()))
    archive_persists = bool(any(v > ARCHIVE_NLL_TOL for v in archive_max_by_arm.values()))
    closure = {
        "old_p0d_verdict": str(old_score.get("verdict", "")),
        "old_p0d_verdict_unchanged": bool(old_readonly["old_p0d_verdict_unchanged"]),
        "old_gh256_nonconvergence_observed": old_gh_observed,
        "new_D2_GH_pass": bool(global_gates["D2-GH"]),
        "old_gh256_nonconvergence_closed": bool(old_gh_observed and global_gates["D2-GH"]),
        "old_independent_quadrature_inconsistency_observed": old_quad_observed,
        "old_tail_failure_observed": old_tail_observed,
        "new_D2_QUAD_pass": bool(global_gates["D2-QUAD"]),
        "new_D2_TAIL_pass": bool(global_gates["D2-TAIL"]),
        "old_independent_quadrature_inconsistency_closed": bool(
            old_quad_observed and global_gates["D2-QUAD"] and global_gates["D2-TAIL"]
        ),
        "old_tail_issue_not_automatic_closure": True,
        "tail_issue_evaluated_by_independent_new_gate": True,
        "old_archive_diff_observed": old_archive_observed,
        "new_archive_diff_max_by_arm": archive_max_by_arm,
        "new_archive_diff_persists": archive_persists,
        "new_D2_ARCHIVE_pass": bool(global_gates["D2-ARCHIVE"]),
        "new_p0d_v2_verdict": verdict,
    }

    old_p0d_archives = {}
    for a in animals:
        old = docs[a]["old_p0d_readonly"]
        old_p0d_archives[a] = {
            "gh_pass": old["old_p0d_cell_gh_pass"],
            "tail_pass": old["old_p0d_cell_tail_pass"],
            "quad_pass": old["old_p0d_cell_quad_pass"],
            "archive_pass": old["old_p0d_cell_archive_pass"],
            "p0d_cell_sha256": old["p0d_cell_sha256"],
        }

    checks = {
        "protocol_ok": bool(proto_info.get("ok") is True and all(p0d_checks.values())),
        "cells_present": bool(len(cells) == len(animals)),
        "old_readonly_ok": bool(old_readonly["old_p0d_verdict_unchanged"]),
        "gates_all_true": bool(all(global_gates.values())),
        "verdict": verdict,
    }
    return {
        "protocol_path": K.PROTOCOL_PATH,
        "protocol_sha256": proto_info.get("protocol_sha256", ""),
        "design_doc": proto_info.get("design_doc", ""),
        "design_sha256": proto_info.get("design_sha256", ""),
        "protocol_info": proto_info,
        "p0d_v2_protocol_checks": p0d_checks,
        "thresholds": _thresholds(),
        "animals": animals,
        "n_animals": int(len(animals)),
        "cells": cells,
        "gates": global_gates,
        "verdict": verdict,
        "all_gates": bool(all(global_gates.values())),
        "cohort_nll_adapted": cohort_nll_adapted,
        "cohort_nll_archive": cohort_nll_archive,
        "contrasts_mean": contrasts_mean,
        "summary": summary,
        "old_p0d_readonly": old_readonly,
        "old_p0d_cell_verdicts": old_p0d_archives,
        "closure_report": closure,
        "checks": checks,
    }


def _aggregate_doc(proto: dict) -> dict:
    vals = _aggregate_vals(proto)
    doc = _base_doc(SCORE_SCHEMA)
    doc.update(vals)
    doc["created_utc"] = _utc_now()
    native = K.json_native(doc)
    native["all_finite"] = bool(_all_finite_strict(native))
    return native


def _validate_score(doc: dict, proto: dict) -> dict:
    errors: list[str] = []
    checks: dict[str, bool] = {}

    def expect(cond: bool, msg: str) -> None:
        if not bool(cond):
            errors.append(msg)

    if not isinstance(doc, dict):
        return {"pass": False, "checks": {}, "errors": ["score must be object"]}
    expect(doc.get("schema") == SCORE_SCHEMA, "schema mismatch")
    expect(doc.get("scored") is False, "scored false")
    expect(doc.get("promotion") == "none", "promotion none")
    expect(doc.get("real_panel_joint_fit_authorized") is False, "joint hold auth")
    expect(doc.get("real_panel_joint_fit_executed") is False, "joint hold exec")
    expect(_all_finite_strict(doc), "score non-finite/null")
    expect(doc.get("all_finite") is True, "all_finite false")
    expect(doc.get("thresholds") == _thresholds(), "thresholds mismatch")
    proto_info = K.sha_check_protocol(proto)
    p0d_checks = _verify_proto(proto)
    expect(proto_info.get("ok") is True, "protocol check failed")
    expect(all(p0d_checks.values()), "p0d_v2 checks failed")
    expect(doc.get("protocol_info", {}).get("ok") == proto_info.get("ok"),
           "protocol info mismatch")
    expect(doc.get("protocol_info", {}).get("checks") == proto_info.get("checks"),
           "protocol info checks mismatch")
    expect(doc.get("p0d_v2_protocol_checks") == p0d_checks, "p0d checks mismatch")
    expect(doc.get("protocol_sha256") == proto_info.get("protocol_sha256"),
           "protocol sha mismatch")
    expect(doc.get("design_sha256") == proto_info.get("design_sha256"),
           "design sha mismatch")

    animal_validations = {}
    animals = list(K.ANIMALS)
    expect(doc.get("animals") == animals, "animals list mismatch")
    expect(doc.get("n_animals") == len(animals), "n_animals mismatch")
    cells = doc.get("cells", {})
    expect(set(cells.keys()) == set(animals), "cells keys mismatch")
    for a in animals:
        path = _cell_path(a)
        if not os.path.exists(path):
            expect(False, f"missing cell file {path}")
            animal_validations[a] = {"pass": False, "errors": ["missing"]}
            continue
        cell_doc = K.load_json(path)
        sha = K.sha_file(path)
        expect(cells.get(a, {}).get("path") == path, f"cell path mismatch {a}")
        expect(cells.get(a, {}).get("sha256") == sha, f"cell sha mismatch {a}")
        expect(_approx_equal(cells.get(a, {}).get("seconds"), cell_doc.get("seconds"), 1e-12),
               f"cell seconds mismatch {a}")
        cv = _validate_cell(cell_doc, proto)
        animal_validations[a] = cv
        expect(cv["pass"] is True, f"cell validation failed {a}: {cv['errors'][:3]}")
    checks["cell_validations_pass"] = bool(all(v.get("pass") for v in animal_validations.values()))

    try:
        fresh = _aggregate_vals(proto)
    except Exception as exc:  # noqa: BLE001
        fresh = None
        expect(False, f"fresh aggregate failed: {exc}")
    if fresh is not None:
        expect(doc.get("gates") == fresh["gates"], "gates recomputation mismatch")
        expect(doc.get("verdict") == fresh["verdict"], "verdict recomputation mismatch")
        expect(doc.get("all_gates") == fresh["all_gates"], "all_gates mismatch")
        expect(_approx_equal(doc.get("cells"), fresh["cells"], 1e-12),
               "cells recomputation mismatch")
        expect(_approx_equal(doc.get("cohort_nll_adapted"), fresh["cohort_nll_adapted"], 1e-12),
               "cohort adapted mismatch")
        expect(_approx_equal(doc.get("cohort_nll_archive"), fresh["cohort_nll_archive"], 1e-12),
               "cohort archive mismatch")
        expect(_approx_equal(doc.get("contrasts_mean"), fresh["contrasts_mean"], 1e-12),
               "contrasts mean mismatch")
        expect(_approx_equal(doc.get("summary"), fresh["summary"], 1e-12),
               "summary mismatch")
        expect(_approx_equal(doc.get("old_p0d_readonly"), fresh["old_p0d_readonly"], 1e-12),
               "old readonly mismatch")
        expect(_approx_equal(doc.get("old_p0d_cell_verdicts"), fresh["old_p0d_cell_verdicts"], 1e-12),
               "old cell verdicts mismatch")
        expect(_approx_equal(doc.get("closure_report"), fresh["closure_report"], 1e-12),
               "closure report mismatch")
        expect(doc.get("checks") == fresh["checks"], "checks mismatch")
        expect(fresh["old_p0d_readonly"]["old_p0d_verdict_unchanged"] is True,
               "old archives verdict changed")
        checks["gates_recomputed"] = bool(
            doc.get("gates") == fresh["gates"]
            and doc.get("verdict") == fresh["verdict"]
            and doc.get("closure_report") == fresh["closure_report"]
        )
        checks["old_readonly"] = bool(fresh["old_p0d_readonly"]["old_p0d_verdict_unchanged"])
        checks["closure_recomputed"] = bool(
            doc.get("closure_report") == fresh["closure_report"]
        )
    else:
        checks["gates_recomputed"] = False
        checks["old_readonly"] = False
        checks["closure_recomputed"] = False
    checks.update({
        "schema": bool(doc.get("schema") == SCORE_SCHEMA),
        "protocol": bool(proto_info.get("ok") is True and all(p0d_checks.values())),
        "finite": bool(_all_finite_strict(doc) and doc.get("all_finite") is True),
    })
    return {
        "pass": bool(len(errors) == 0),
        "checks": checks,
        "errors": errors,
        "cell_validations": {
            a: {"pass": bool(v.get("pass")), "errors": v.get("errors", [])}
            for a, v in animal_validations.items()
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_check(_args: argparse.Namespace) -> None:
    proto = K.require_protocol()
    proto_info = K.sha_check_protocol(proto)
    p0d_checks = _verify_proto(proto)
    old_score_ok = os.path.exists(OLD_SCORE_PATH)
    old_val_ok = os.path.exists(OLD_VALIDATION_PATH)
    cells_old_ok = all(
        os.path.exists(K.old_p0b_cell_path(a))
        and os.path.exists(K.old_p1_cell_path(a))
        and os.path.exists(K.old_p0d_cell_path(a))
        for a in K.ANIMALS
    )
    cache_ok = os.path.exists(K.COUNTS_CACHE)
    ok = bool(
        proto_info.get("ok") is True
        and all(p0d_checks.values())
        and old_score_ok and old_val_ok and cells_old_ok and cache_ok
    )
    out = {
        "protocol": proto_info,
        "p0d_v2_protocol_checks": p0d_checks,
        "old_score_present": old_score_ok,
        "old_validation_present": old_val_ok,
        "old_cells_present": cells_old_ok,
        "counts_cache_present": cache_ok,
        "pass": ok,
    }
    print(json.dumps(K.json_native(out), indent=1, sort_keys=True))
    if not ok:
        raise SystemExit(1)


def cmd_cell(args: argparse.Namespace) -> None:
    proto = K.require_protocol()
    if args.animal not in K.ANIMALS:
        raise SystemExit(f"unknown animal: {args.animal}")
    cell = _run_animal(proto, args.animal)
    val = _validate_cell(cell, proto)
    path = _cell_path(args.animal)
    K.write_json(path, cell)
    out = {
        "path": path,
        "sha256": K.sha_file(path),
        "animal": args.animal,
        "verdict": cell["checks"]["verdict"],
        "gates": cell["checks"]["gates"],
        "validation_pass": val["pass"],
        "validation_errors": val["errors"],
        "seconds": cell["seconds"],
    }
    print(json.dumps(K.json_native(out), indent=1, sort_keys=True))
    if not val["pass"]:
        raise SystemExit(1)


def cmd_cells(_args: argparse.Namespace) -> None:
    proto = K.require_protocol()
    results = {}
    ok = True
    for animal in K.ANIMALS:
        cell = _run_animal(proto, animal)
        val = _validate_cell(cell, proto)
        path = _cell_path(animal)
        K.write_json(path, cell)
        results[animal] = {
            "path": path,
            "sha256": K.sha_file(path),
            "verdict": cell["checks"]["verdict"],
            "gates": cell["checks"]["gates"],
            "validation_pass": val["pass"],
            "validation_errors": val["errors"],
            "seconds": cell["seconds"],
        }
        ok = ok and val["pass"]
        print(json.dumps(K.json_native({animal: results[animal]}), sort_keys=True))
    print(json.dumps(K.json_native({
        "animals": list(K.ANIMALS), "results": results, "validation_pass": ok,
    }), indent=1, sort_keys=True))
    if not ok:
        raise SystemExit(1)


def cmd_aggregate(_args: argparse.Namespace) -> None:
    proto = K.require_protocol()
    doc = _aggregate_doc(proto)
    K.write_json(SCORE_PATH, doc)
    out = {
        "path": SCORE_PATH,
        "sha256": K.sha_file(SCORE_PATH),
        "verdict": doc["verdict"],
        "gates": doc["gates"],
        "closure_report": doc["closure_report"],
        "old_p0d_verdict_unchanged": doc["old_p0d_readonly"]["old_p0d_verdict_unchanged"],
    }
    print(json.dumps(K.json_native(out), indent=1, sort_keys=True))


def cmd_validate(_args: argparse.Namespace) -> None:
    proto = K.require_protocol()
    if not os.path.exists(SCORE_PATH):
        raise SystemExit(f"missing score: {SCORE_PATH}")
    score = K.load_json(SCORE_PATH)
    val = _validate_score(score, proto)
    out_doc = _base_doc(VALIDATION_SCHEMA)
    out_doc.update({
        "protocol_path": K.PROTOCOL_PATH,
        "protocol_sha256": K.sha_file(K.PROTOCOL_PATH),
        "design_doc": score.get("design_doc", ""),
        "design_sha256": score.get("design_sha256", ""),
        "score_path": SCORE_PATH,
        "score_sha256": K.sha_file(SCORE_PATH),
        "pass": bool(val["pass"]),
        "all_checks_pass": bool(val["pass"]),
        "checks": val["checks"],
        "errors": val["errors"],
        "cell_validations": val.get("cell_validations", {}),
        "score_verdict": score.get("verdict"),
        "score_gates": score.get("gates"),
        "created_utc": _utc_now(),
    })
    native = K.json_native(out_doc)
    native["all_finite"] = bool(_all_finite_strict(native))
    K.write_json(VALIDATION_PATH, native)
    print(json.dumps(K.json_native({
        "path": VALIDATION_PATH,
        "sha256": K.sha_file(VALIDATION_PATH),
        "pass": native["pass"],
        "errors": native["errors"],
        "score_verdict": native["score_verdict"],
        "score_gates": native["score_gates"],
    }), indent=1, sort_keys=True))
    if not native["pass"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-D v2 independent quadrature/tail audit")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    pc = sub.add_parser("cell")
    pc.add_argument("--animal", required=True)
    sub.add_parser("cells")
    sub.add_parser("aggregate")
    sub.add_parser("validate")
    args = parser.parse_args()
    if args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "cell":
        cmd_cell(args)
    elif args.cmd == "cells":
        cmd_cells(args)
    elif args.cmd == "aggregate":
        cmd_aggregate(args)
    elif args.cmd == "validate":
        cmd_validate(args)
    else:
        raise SystemExit(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
