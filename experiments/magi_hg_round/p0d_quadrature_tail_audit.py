"""P0-D deterministic 1D quadrature and tail audit (read-only archive audit)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import betainc, gammaincc, gammaln

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p1_external_mouse_replication as p1
from experiments.magi_hg_round import p2_cosmoothing as p2c
from experiments.magi_hg_round import p2_obs_scaling as po

CELL_DIR = "results/magi_hg/p0d_quadrature_tail_audit_cells"
SCORE_PATH = "results/magi_hg/p0d_quadrature_tail_audit_score.json"
VALIDATION_PATH = "results/magi_hg/p0d_quadrature_tail_audit_validation.json"
CELL_SCHEMA = "magi_hg.p0d_quadrature_tail_audit.cell.v1"
SCORE_SCHEMA = "magi_hg.p0d_quadrature_tail_audit.score.v1"
VALIDATION_SCHEMA = "magi_hg.p0d_quadrature_tail_audit.validation.v1"
P0B_PROTOCOL_PATH = "results/magi_hg/p0b_distribution_ablation_protocol.json"
P0B_CELL_DIR = "results/magi_hg/p0b_distribution_ablation_cells"
M6_FROZEN_SHA = "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e"

ANIMALS = tuple(C.ANIMALS)
PRIORITY_ANIMALS = tuple(C.PRIORITY_ANIMALS)
ARMS = ("S0", "S1", "S2", "S3", "S4", "S4_uncal")
GH_ORDERS = (16, 32, 64, 128, 256)
GH_LP_TOL = 1e-6
GH_TAIL_TOL = 1e-6
QUAD_NWORST = 20
QUAD_TOL = 1e-7
MOMENT_TOL = 1e-7
MEANP_TOL = 1e-8
ARCHIVE_TOL = 5e-3
DT = float(C.DT)
LOG_DT = math.log(DT)
FIT_BINS = int(C.FIT_BINS)
TOTAL_BINS = int(C.TOTAL_BINS)
HORIZON = int(C.HORIZON)
ORIGINS = tuple(int(x) for x in C.ORIGINS)
PROBES = tuple(int(x) for x in C.PROBES)
POOL = tuple(int(x) for x in C.POOL)
TAIL_THRESHOLDS = tuple(int(x) for x in C.TAIL_THRESHOLDS)
S3_S_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
S3_TRAIN_ORIGINS = tuple(200 + 4 * i for i in range(60))
S3_TRAIN_HORIZON = 4
GATES = ("G-PROTO", "G-DATA", "G-QUAD", "G-QUAD-XCHECK", "G-TAIL",
         "G-MOMENT", "G-MEANP", "G-ARCHIVE", "G-REPRO", "G-FIN")
S3_TIE_TOL = 1e-12
NLL_FLOOR = float(C.NLL_FLOOR)
LOG_NLL_FLOOR = math.log(NLL_FLOOR)
TINY = 1e-300
MOMENT_ORDER = max(GH_ORDERS)
DECODER_REPRO_TOL = 1e-6


def _cell_path(animal: str) -> str:
    return f"{CELL_DIR}/{animal}_p0d_quadrature_tail_audit_cell.json"


def _p0b_cell_path(animal: str) -> str:
    return f"{P0B_CELL_DIR}/{animal}_p0b_distribution_ablation_cell.json"


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _base_doc(kind: str) -> dict:
    return {
        "schema": CELL_SCHEMA if kind == "cell" else (SCORE_SCHEMA if kind == "score" else VALIDATION_SCHEMA),
        "scored": False,
        "promotion": "none",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_path": C.PROTOCOL_PATH,
        "protocol_sha256": C.PROTOCOL_SHA256,
        "design_doc": C.DESIGN_DOC,
        "design_doc_sha256": C.DESIGN_DOC_SHA256,
    }


def _verify_p0d_protocol(proto: dict) -> dict:
    pd = proto["p0d"]
    checks = {
        "gh_orders": tuple(int(x) for x in pd["gh_orders"]) == GH_ORDERS,
        "gh_logprob_tol": float(pd["gh_convergence_logprob_tol"]) == GH_LP_TOL,
        "gh_tail_tol": float(pd["gh_convergence_tail_tol"]) == GH_TAIL_TOL,
        "quad_nworst": int(pd["quad_crosscheck_n_worst_per_animal"]) == QUAD_NWORST,
        "quad_tol": float(pd["quad_crosscheck_tol"]) == QUAD_TOL,
        "moment_tol": float(pd["moment_tol"]) == MOMENT_TOL,
        "mean_preserve_tol": float(pd["mean_preserve_tol"]) == MEANP_TOL,
        "archive_nll_tol": float(pd["archive_nll_tol"]) == ARCHIVE_TOL,
        "s3_s_grid": tuple(float(x) for x in pd["s3_s_grid"]) == S3_S_GRID,
        "s3_train_origins": tuple(int(x) for x in pd["s3_train_origins"]) == S3_TRAIN_ORIGINS,
        "s3_train_horizon": int(pd["s3_train_horizon"]) == S3_TRAIN_HORIZON,
        "arms": tuple(pd["arms"]) == ARMS,
        "gates": tuple(pd["gates"]) == GATES,
        "common_animals": tuple(proto["common"]["animals"]) == ANIMALS,
        "common_origins": tuple(int(x) for x in proto["common"]["origins"]) == ORIGINS,
        "common_probes": tuple(int(x) for x in proto["common"]["probes"]) == PROBES,
        "common_pool": tuple(int(x) for x in proto["common"]["pool"]) == POOL,
        "common_tails": tuple(int(x) for x in proto["common"]["tail_thresholds"]) == TAIL_THRESHOLDS,
        "common_fit_bins": int(proto["common"]["fit_bins"]) == FIT_BINS,
        "common_total_bins": int(proto["common"]["total_bins"]) == TOTAL_BINS,
        "common_horizon": int(proto["common"]["horizon"]) == HORIZON,
        "common_dt": float(proto["common"]["dt"]) == DT,
        "m6_frozen": C.sha_file("experiments/magi_hg_round/m6_plds.py") == M6_FROZEN_SHA,
    }
    return checks


def _poisson_logprob(log_mean: np.ndarray, y: np.ndarray) -> np.ndarray:
    lm = np.asarray(log_mean, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    rate = np.exp(np.clip(lm, -745.0, 700.0))
    log_mu = np.log(np.maximum(rate, TINY))
    lp = np.where(yy == 0.0, 0.0, yy * log_mu) - rate - gammaln(yy + 1.0)
    return lp


def _poisson_point_logprob(mu: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    log_mu = np.log(np.maximum(mu_a, TINY))
    lp = y_a * log_mu - mu_a - gammaln(y_a + 1.0)
    return np.maximum(lp, LOG_NLL_FLOOR)


def _nb_logprob(mu: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    out = np.empty(mu_a.shape, dtype=np.float64)
    pos = v_a > 0.0
    if np.any(~pos):
        out[~pos] = _poisson_point_logprob(mu_a[~pos], y_a[~pos])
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


def _sb_tail(nb_mean: np.ndarray, nb_v: np.ndarray, thresholds: tuple[int, ...]) -> np.ndarray:
    mu_a = np.asarray(nb_mean, dtype=np.float64).reshape(-1)
    v_a = np.asarray(nb_v, dtype=np.float64).reshape(-1)
    out = np.empty((mu_a.size, len(thresholds)), dtype=np.float64)
    tiny_v = v_a <= 1e-8
    pos = ~tiny_v
    for ki, k in enumerate(thresholds):
        if np.any(tiny_v):
            out[tiny_v, ki] = gammaincc(float(k), mu_a[tiny_v])
        if np.any(pos):
            mup = np.maximum(mu_a[pos], TINY)
            vp = v_a[pos]
            r = 1.0 / np.expm1(np.minimum(vp, 700.0))
            p = r / (r + mup)
            # P(Y >= k) = 1 - I_p(r, k) = I_{1-p}(k, r)
            val = betainc(float(k), r, np.clip(1.0 - p, 0.0, 1.0))
            out[pos, ki] = val
    return np.clip(out, 0.0, 1.0)


class _Quadvals:
    """Per-array GH values at every frozen order with exact v=0 Poisson path."""

    def __init__(self, log_mean: np.ndarray, v: np.ndarray, y: np.ndarray | None,
                 thresholds: tuple[int, ...], orders: tuple[int, ...], with_tail: bool):
        self.lm = np.asarray(log_mean, dtype=np.float64).reshape(-1)
        self.v = np.asarray(v, dtype=np.float64).reshape(-1)
        self.y = None if y is None else np.asarray(y, dtype=np.float64).reshape(-1)
        self.thr = thresholds
        self.orders = orders
        self.with_tail = bool(with_tail)
        self.n = self.lm.size
        self.pos = self.v > 0.0
        self.neg = ~self.pos
        self.lp_seq: list[np.ndarray] = []
        self.tail_seq: list[np.ndarray] = []
        if self.y is not None:
            if np.any(self.neg):
                lp_neg = _poisson_logprob(self.lm[self.neg], self.y[self.neg])
            for order in orders:
                arr = np.empty(self.n, dtype=np.float64)
                if np.any(self.neg):
                    arr[self.neg] = lp_neg
                if np.any(self.pos):
                    arr[self.pos] = C.quadrature_marginal_batch(
                        self.lm[self.pos], self.v[self.pos], self.y[self.pos], order
                    )[0]
                self.lp_seq.append(arr)
        if self.with_tail:
            if np.any(self.neg):
                rate_neg = np.exp(np.clip(self.lm[self.neg], -745.0, 700.0))
                tail_neg = np.stack(
                    [gammaincc(float(k), rate_neg) for k in thresholds], axis=1
                )
            for order in orders:
                arr = np.empty((self.n, len(thresholds)), dtype=np.float64)
                if np.any(self.neg):
                    arr[self.neg] = tail_neg
                if np.any(self.pos):
                    arr[self.pos] = C.quadrature_tail_batch(
                        self.lm[self.pos], self.v[self.pos], thresholds, order
                    )
                self.tail_seq.append(arr)


def _adaptive_select(seq: list[np.ndarray], tol: float) -> dict:
    """Select first pair diff <= tol; return value, order, maxdiff, pointwise diff."""
    for idx in range(1, len(seq)):
        d = np.abs(seq[idx] - seq[idx - 1])
        maxd = float(np.max(d))
        if maxd <= tol:
            return {
                "value": seq[idx],
                "order_used": int(idx + 1),  # placeholder replaced by caller order
                "order_index": idx,
                "max_refine_diff": maxd,
                "converged": True,
                "pointwise_diff": d,
            }
    idx = len(seq) - 1
    d = np.abs(seq[idx] - seq[idx - 1])
    return {
        "value": seq[idx],
        "order_index": idx,
        "max_refine_diff": float(np.max(d)),
        "converged": False,
        "pointwise_diff": d,
    }


def _adaptive_lp(log_mean: np.ndarray, v: np.ndarray, y: np.ndarray,
                 orders: tuple[int, ...] = GH_ORDERS, tol: float = GH_LP_TOL) -> dict:
    qv = _Quadvals(log_mean, v, y, TAIL_THRESHOLDS, orders, with_tail=False)
    sel = _adaptive_select(qv.lp_seq, tol)
    sel["order_used"] = int(orders[sel["order_index"]])
    return sel


def _eval_quad_logprob_scalar(s: float, v: float, y: float) -> float:
    """Independent scipy.integrate.quad reference for log q(y|m,v)."""
    if v <= 0.0:
        return float(np.maximum(_poisson_logprob(np.array([s]), np.array([y]))[0], LOG_NLL_FLOOR))
    sd = math.sqrt(v)
    y = float(y)
    lg = float(gammaln(y + 1.0))
    # Mode in z for y>0 is (log(y)-s)/sd; include as split point when inside range.
    split = None
    if y > 0.0:
        z0 = (math.log(y) - s) / sd
        if -12.0 < z0 < 12.0:
            split = [z0]

    def logpois(z: float) -> float:
        eta = s + sd * z
        if eta > 700.0:
            return -math.inf
        return y * eta - math.exp(eta) - lg

    zgrid = np.linspace(-12.0, 12.0, 2001)
    vals = np.array([logpois(float(z)) for z in zgrid])
    mmax = float(np.max(vals))
    if not math.isfinite(mmax):
        return float(LOG_NLL_FLOOR)
    norm = 1.0 / math.sqrt(2.0 * math.pi)

    def integrand(z: float) -> float:
        lp = logpois(z)
        if lp < mmax - 745.0:
            return 0.0
        return math.exp(lp - mmax) * math.exp(-0.5 * z * z) * norm

    val, _err = quad(
        integrand, -12.0, 12.0, points=split, epsabs=1e-14, epsrel=1e-12, limit=400
    )
    if val <= 0.0 or not math.isfinite(val):
        return float(LOG_NLL_FLOOR)
    return float(max(mmax + math.log(val), LOG_NLL_FLOOR))


def _quad_tail_scalar(s: float, v: float, thresholds: tuple[int, ...]) -> np.ndarray:
    """Independent scipy.integrate.quad reference for P(Y>=k|m,v)."""
    if v <= 0.0:
        rate = math.exp(min(max(s, -745.0), 700.0))
        return np.array([float(gammaincc(float(k), rate)) for k in thresholds], dtype=np.float64)
    sd = math.sqrt(v)
    norm = 1.0 / math.sqrt(2.0 * math.pi)
    out = np.empty(len(thresholds), dtype=np.float64)
    for ki, k in enumerate(thresholds):
        kk = float(k)

        def integrand(z: float) -> float:
            eta = s + sd * z
            if eta > 700.0:
                lam = math.exp(700.0)
            else:
                lam = math.exp(eta)
            return float(gammaincc(kk, lam)) * math.exp(-0.5 * z * z) * norm

        val, _err = quad(
            integrand, -12.0, 12.0, epsabs=1e-12, epsrel=1e-12, limit=300
        )
        out[ki] = float(val)
    return out


def _analytic_moments_from_logmean_v(log_mean: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E[Y]=exp(m+0.5v); Var(Y)=E[Y]+E[Y]^2*expm1(v), m=log_mean."""
    lm = np.asarray(log_mean, dtype=np.float64)
    vv = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    mean = np.exp(np.clip(lm + 0.5 * vv, -745.0, 700.0))
    em1 = np.expm1(vv)
    var = mean + mean * mean * np.maximum(em1, 0.0)
    return mean, var


def _moments_nodes(log_mean: np.ndarray, v: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    lm = np.asarray(log_mean, dtype=np.float64).reshape(-1)
    vv = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    u, w = C.gh_nodes(order)
    sd = np.sqrt(2.0 * vv)
    eta = lm[:, None] + sd[:, None] * u[None, :]
    lam = np.exp(np.clip(eta, -745.0, 700.0))
    mean = lam @ w
    second = (lam + lam * lam) @ w
    var = second - mean * mean
    return mean, np.maximum(var, 0.0)


def _propagate_filter_arrays(ms, Ps, A, Q, W, a, origins, horizon):
    O = len(origins)
    m = W.shape[0]
    eta = np.empty((O, horizon, m), dtype=np.float64)
    vp = np.empty((O, horizon, m), dtype=np.float64)
    for oi, r0 in enumerate(origins):
        r0 = int(r0)
        m_pred = np.asarray(ms[r0 - 1], dtype=np.float64).copy()
        P_pred = 0.5 * (np.asarray(Ps[r0 - 1], dtype=np.float64)
                        + np.asarray(Ps[r0 - 1], dtype=np.float64).T)
        for hi in range(horizon):
            m_pred = A @ m_pred
            P_pred = A @ P_pred @ A.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
            eta[oi, hi] = a + W @ m_pred
            vp[oi, hi] = np.einsum("ij,jk,ik->i", W, P_pred, W)
    return eta, vp


def _select_s3_scales(animal: str, eta_train: np.ndarray, vp_train: np.ndarray,
                      obs_train: np.ndarray) -> tuple[list[float], dict]:
    vp_train = np.maximum(vp_train, 0.0)
    selected: list[float] = []
    per_probe = {}
    for ui, probe in enumerate(PROBES):
        eb = eta_train[:, :, ui]
        vp = vp_train[:, :, ui]
        yy = obs_train[:, :, ui].astype(np.float64)
        mu_tr, _ = _analytic_moments_from_logmean_v(LOG_DT + eb, vp)
        nll_by_s = []
        for s in S3_S_GRID:
            if s == 0.0:
                lp = _poisson_point_logprob(mu_tr.reshape(-1), yy.reshape(-1)).reshape(yy.shape)
            else:
                lm_s = LOG_DT + eb - 0.5 * (s - 1.0) * vp
                sel = _adaptive_lp(lm_s.reshape(-1), (s * vp).reshape(-1), yy.reshape(-1))
                lp = np.maximum(sel["value"], LOG_NLL_FLOOR).reshape(yy.shape)
            nll_by_s.append(float(np.mean(-lp)))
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
            "train_nll_mean": float(best_val),
            "train_nll_by_s": [float(x) for x in nll_by_s],
        }
    s_vec = np.asarray(selected, dtype=np.float64)
    meta = {
        "per_probe": per_probe,
        "s_selected_by_probe": selected,
        "s_selected_mean": float(np.mean(s_vec)),
        "n_zero": int(np.sum(s_vec == 0.0)),
        "n_one": int(np.sum(s_vec == 1.0)),
        "no_eval_window_data_used": bool(
            max(S3_TRAIN_ORIGINS) + S3_TRAIN_HORIZON - 1 <= FIT_BINS - 1
        ),
        "animal": animal,
    }
    return selected, meta


def _arm_nll_from_logp(logp: np.ndarray, obs_shape: tuple[int, int, int]) -> dict:
    lp = np.maximum(np.asarray(logp, dtype=np.float64), LOG_NLL_FLOOR).reshape(obs_shape)
    nll = -lp
    return {
        "all": float(np.mean(nll)),
        "h4": float(np.mean(nll[:, 3, :])),
        "h8": float(np.mean(nll[:, 7, :])),
    }


def _run_animal(animal: str) -> dict:
    t0 = time.time()
    proto, proto_info = C.verify_protocol()
    p0d_proto_checks = _verify_p0d_protocol(proto)
    p1_proto, p1_info = p1.load_protocol()
    p0b_proto = C.load_json(P0B_PROTOCOL_PATH)
    p0b_path = _p0b_cell_path(animal)
    p0b = C.load_json(p0b_path)
    p1_rec = p0b_proto["model"]["p1_cells"][animal]
    p1_path = p1_rec["cell_path"]
    p1_cell = C.load_json(p1_path)
    loaded = p1.load_animal_counts(p1_proto, animal)
    Y = np.asarray(loaded["Y"], dtype=np.int64)
    hist_full = Y.astype(np.float64)
    y_sha = _sha_bytes(np.ascontiguousarray(Y.astype("<i8")).tobytes())

    source = loaded["source"]
    data_checks = {
        "counts_shape": list(Y.shape) == [TOTAL_BINS, 40],
        "counts_sha_actual": y_sha,
        "counts_sha_source": source["counts_sha256"],
        "p0b_counts_sha_match": y_sha == p0b["source"]["counts_sha256"],
        "p1_counts_sha_match": y_sha == p1_cell["source"]["counts_sha256"],
        "p1_protocol_counts_sha": p1_rec.get("counts_sha256") == y_sha,
        "p0b_shape_match": list(Y.shape) == list(p0b["source"]["counts_shape"]),
        "p1_shape_match": list(Y.shape) == list(p1_cell["source"]["counts_shape"]),
        "probes_match": source["probe_indices"] == list(PROBES)
        and p0b["source"]["probe_indices"] == list(PROBES),
        "pool_match": source["pool_indices"] == list(POOL)
        and p0b["source"]["pool_indices"] == list(POOL),
        "window_match": source["window_s_half_open"] == p0b["source"]["window_s_half_open"]
        and source["window_s_half_open"] == p1_cell["source"]["window_s_half_open"],
        "p1_gdata_checks": bool(all(loaded["gdata_checks"].values())),
        "p0b_gdata_checks": bool(all(p0b["gdata_checks"].values())),
    }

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
    n_steps = int(max(ORIGINS))
    _, _, ms, Ps = p2c.filter_history_masked(
        hist_full[:, list(POOL)], filter_params, "poisson", DT, [],
        return_series=True, n_steps=n_steps,
    )
    ms = np.asarray(ms, dtype=np.float64)
    Ps = np.asarray(Ps, dtype=np.float64)
    plugin_dec = po.fit_probe_decoders(ms[:FIT_BINS], hist_full[:FIT_BINS], list(PROBES), DT)
    plugin_a = np.asarray(plugin_dec["a"], dtype=np.float64)
    plugin_W = np.asarray(plugin_dec["W"], dtype=np.float64)
    dec_diff_W = float(np.max(np.abs(plugin_W - arch_W)))
    dec_diff_a = float(np.max(np.abs(plugin_a - arch_a)))
    decoder_max_diff = max(dec_diff_W, dec_diff_a)

    eta_eval, v_raw_eval = _propagate_filter_arrays(
        ms, Ps, A, Q_calc, plugin_W, plugin_a, ORIGINS, HORIZON
    )
    v_eval = np.maximum(v_raw_eval, 0.0)
    obs_future = np.stack(
        [hist_full[int(r0):int(r0) + HORIZON, list(PROBES)] for r0 in ORIGINS],
        axis=0,
    ).astype(np.float64)
    shape = obs_future.shape  # (O,H,m)
    y_flat = obs_future.reshape(-1)
    log_mean_common = LOG_DT + eta_eval + 0.5 * v_eval
    mu_common = np.exp(np.clip(log_mean_common, -745.0, 700.0))

    # S3 calibration (training window only), independent adaptive GH selection.
    eta_train, v_raw_train = _propagate_filter_arrays(
        ms, Ps, A, Q_calc, plugin_W, plugin_a, S3_TRAIN_ORIGINS, S3_TRAIN_HORIZON
    )
    obs_train = np.stack(
        [
            [hist_full[int(r0) + hi, list(PROBES)] for hi in range(S3_TRAIN_HORIZON)]
            for r0 in S3_TRAIN_ORIGINS
        ],
        axis=0,
    ).astype(np.float64)
    s_list, s3_meta = _select_s3_scales(
        animal, eta_train, np.maximum(v_raw_train, 0.0), obs_train
    )
    s_vec = np.asarray(s_list, dtype=np.float64)
    arch_s = [float(x) for x in p0b["s3_calibration"]["s_selected_by_probe"]]
    s_repro_match = bool(s_list == arch_s)
    s_repro = {
        "adapted": s_list,
        "archived": arch_s,
        "match": s_repro_match,
        "max_abs_diff": float(np.max(np.abs(s_vec - np.asarray(arch_s, dtype=np.float64)))),
    }

    # Arm log-prob and tails with adaptive GH.
    arm_lp: dict[str, np.ndarray] = {}
    arm_tail: dict[str, np.ndarray] = {}
    arm_gh: dict[str, dict] = {}
    lp_convs = []
    tail_convs = []

    # S0
    lp_s0 = _poisson_point_logprob(mu_common.reshape(-1), y_flat)
    tail_s0 = _sb_tail(mu_common.reshape(-1), np.zeros(mu_common.size), TAIL_THRESHOLDS)
    arm_lp["S0"] = lp_s0
    arm_tail["S0"] = tail_s0
    arm_gh["S0"] = {
        "method": "exact_poisson",
        "logprob_order_used": 0,
        "logprob_max_refine_diff": 0.0,
        "logprob_converged": True,
        "tail_order_used": 0,
        "tail_max_refine_diff": 0.0,
        "tail_converged": True,
        "logprob_point_diff": np.zeros(y_flat.size),
        "tail_point_diff": np.zeros(y_flat.size),
        "tail_values": tail_s0,
    }
    # S1
    lp_s1 = _nb_logprob(mu_common.reshape(-1), v_eval.reshape(-1), y_flat)
    tail_s1 = _sb_tail(mu_common.reshape(-1), v_eval.reshape(-1), TAIL_THRESHOLDS)
    arm_lp["S1"] = lp_s1
    arm_tail["S1"] = tail_s1
    arm_gh["S1"] = {
        "method": "exact_nb_closed_form",
        "logprob_order_used": 0,
        "logprob_max_refine_diff": 0.0,
        "logprob_converged": True,
        "tail_order_used": 0,
        "tail_max_refine_diff": 0.0,
        "tail_converged": True,
        "logprob_point_diff": np.zeros(y_flat.size),
        "tail_point_diff": np.zeros(y_flat.size),
        "tail_values": tail_s1,
    }
    # S2 / S4_uncal
    lm_s2 = (LOG_DT + eta_eval).reshape(-1)
    v_flat = v_eval.reshape(-1)
    qv_s2 = _Quadvals(lm_s2, v_flat, y_flat, TAIL_THRESHOLDS, GH_ORDERS, with_tail=True)
    sel_lp_s2 = _adaptive_select(qv_s2.lp_seq, GH_LP_TOL)
    sel_tail_s2 = _adaptive_select(qv_s2.tail_seq, GH_TAIL_TOL)
    lp_s2 = np.maximum(sel_lp_s2["value"], LOG_NLL_FLOOR)
    tail_s2 = np.clip(sel_tail_s2["value"], 0.0, 1.0)
    s2_gh = {
        "method": "adaptive_gh",
        "logprob_order_used": int(GH_ORDERS[sel_lp_s2["order_index"]]),
        "logprob_max_refine_diff": float(sel_lp_s2["max_refine_diff"]),
        "logprob_converged": bool(sel_lp_s2["converged"]),
        "tail_order_used": int(GH_ORDERS[sel_tail_s2["order_index"]]),
        "tail_max_refine_diff": float(sel_tail_s2["max_refine_diff"]),
        "tail_converged": bool(sel_tail_s2["converged"]),
        "logprob_point_diff": sel_lp_s2["pointwise_diff"],
        "tail_point_diff": np.max(sel_tail_s2["pointwise_diff"], axis=1),
        "tail_values": tail_s2,
    }
    arm_lp["S2"] = lp_s2
    arm_tail["S2"] = tail_s2
    arm_gh["S2"] = s2_gh
    arm_lp["S4_uncal"] = lp_s2
    arm_tail["S4_uncal"] = tail_s2
    arm_gh["S4_uncal"] = s2_gh
    # S3 / S4
    lm_s3_arr = LOG_DT + eta_eval - 0.5 * (s_vec[None, None, :] - 1.0) * v_eval
    v_s3_arr = s_vec[None, None, :] * v_eval
    qv_s3 = _Quadvals(
        lm_s3_arr.reshape(-1), v_s3_arr.reshape(-1), y_flat,
        TAIL_THRESHOLDS, GH_ORDERS, with_tail=True,
    )
    sel_lp_s3 = _adaptive_select(qv_s3.lp_seq, GH_LP_TOL)
    sel_tail_s3 = _adaptive_select(qv_s3.tail_seq, GH_TAIL_TOL)
    lp_s3 = np.maximum(sel_lp_s3["value"], LOG_NLL_FLOOR)
    tail_s3 = np.clip(sel_tail_s3["value"], 0.0, 1.0)
    s3_gh = {
        "method": "adaptive_gh",
        "logprob_order_used": int(GH_ORDERS[sel_lp_s3["order_index"]]),
        "logprob_max_refine_diff": float(sel_lp_s3["max_refine_diff"]),
        "logprob_converged": bool(sel_lp_s3["converged"]),
        "tail_order_used": int(GH_ORDERS[sel_tail_s3["order_index"]]),
        "tail_max_refine_diff": float(sel_tail_s3["max_refine_diff"]),
        "tail_converged": bool(sel_tail_s3["converged"]),
        "logprob_point_diff": sel_lp_s3["pointwise_diff"],
        "tail_point_diff": np.max(sel_tail_s3["pointwise_diff"], axis=1),
        "tail_values": tail_s3,
    }
    arm_lp["S3"] = lp_s3
    arm_tail["S3"] = tail_s3
    arm_gh["S3"] = s3_gh
    arm_lp["S4"] = lp_s3
    arm_tail["S4"] = tail_s3
    arm_gh["S4"] = s3_gh

    for arm in ARMS:
        lp_convs.append(bool(arm_gh[arm]["logprob_converged"]))
        tail_convs.append(bool(arm_gh[arm]["tail_converged"]))

    # NLL tables and archive comparison.
    nll_adapted: dict[str, dict] = {}
    nll_archive: dict[str, dict] = {}
    archive_diff: dict[str, dict] = {}
    archive_ok = True
    for arm in ARMS:
        nll_adapted[arm] = _arm_nll_from_logp(arm_lp[arm], shape)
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
        d["max"] = float(max(d.values()))
        d["pass"] = bool(d["max"] <= ARCHIVE_TOL)
        archive_diff[arm] = d
        archive_ok = archive_ok and d["pass"]

    # Tail validity / convergence summary.
    tail_summary = {}
    tail_valid_ok = True
    tail_conv_ok = True
    for arm in ARMS:
        tv = arm_tail[arm]
        finite = bool(np.isfinite(tv).all())
        in_range = bool(float(np.min(tv)) >= -1e-9 and float(np.max(tv)) <= 1.0 + 1e-9)
        gh = arm_gh[arm]
        max_tail_summary = [float(x) for x in np.mean(tv, axis=0)]
        tail_summary[arm] = {
            "tail_prob_mean_by_threshold": max_tail_summary,
            "tail_prob_min": float(np.min(tv)),
            "tail_prob_max": float(np.max(tv)),
            "tail_finite": finite,
            "tail_in_unit_interval": in_range,
            "tail_order_used": int(gh["tail_order_used"]),
            "tail_max_refine_diff": float(gh["tail_max_refine_diff"]),
            "tail_converged": bool(gh["tail_converged"]),
        }
        tail_valid_ok = tail_valid_ok and finite and in_range
        tail_conv_ok = tail_conv_ok and bool(gh["tail_converged"])

    # scipy.integrate.quad cross-check: 20 worst log-prob and 20 worst tail points per arm.
    quad_report: dict[str, dict] = {}
    quad_ok = True
    quad_arms_checked = 0
    for arm in ARMS:
        gh = arm_gh[arm]
        if arm in ("S0", "S1"):
            quad_report[arm] = {
                "method": gh["method"],
                "checked": False,
                "reason": "exact closed form arm, no GH integral",
                "n_logprob_points": 0,
                "n_tail_points": 0,
                "max_logprob_abs_diff": 0.0,
                "max_tail_abs_diff": 0.0,
                "pass": True,
            }
            continue
        quad_arms_checked += 1
        lp_diff = np.asarray(gh["logprob_point_diff"], dtype=np.float64)
        tail_diff = np.asarray(gh["tail_point_diff"], dtype=np.float64)
        nlp = min(QUAD_NWORST, lp_diff.size)
        ntail = min(QUAD_NWORST, tail_diff.size)
        idx_lp = np.argsort(-lp_diff, kind="mergesort")[:nlp]
        idx_tail = np.argsort(-tail_diff, kind="mergesort")[:ntail]
        lm_flat = (lm_s2 if arm in ("S2", "S4_uncal") else lm_s3_arr.reshape(-1))
        v_flat_arm = (v_flat if arm in ("S2", "S4_uncal") else v_s3_arr.reshape(-1))
        lp_val = arm_lp[arm]
        tail_val = arm_tail[arm]
        max_lp_err = 0.0
        for idx in idx_lp:
            ref = _eval_quad_logprob_scalar(float(lm_flat[idx]), float(v_flat_arm[idx]),
                                            float(y_flat[idx]))
            max_lp_err = max(max_lp_err, abs(ref - float(lp_val[idx])))
        max_tail_err = 0.0
        for idx in idx_tail:
            ref_tail = _quad_tail_scalar(float(lm_flat[idx]), float(v_flat_arm[idx]),
                                         TAIL_THRESHOLDS)
            max_tail_err = max(max_tail_err, float(np.max(np.abs(ref_tail - tail_val[idx]))))
        qok = bool(max_lp_err <= QUAD_TOL and max_tail_err <= QUAD_TOL)
        quad_report[arm] = {
            "checked": True,
            "n_logprob_points": int(nlp),
            "n_tail_points": int(ntail),
            "max_logprob_abs_diff": float(max_lp_err),
            "max_tail_abs_diff": float(max_tail_err),
            "logprob_selection": "top_abs_refine_diff_at_selected_order",
            "tail_selection": "top_max_threshold_abs_refine_diff_at_selected_order",
            "pass": qok,
        }
        quad_ok = quad_ok and qok
    quad_ok = bool(quad_ok and quad_arms_checked == 4)

    # Analytic moments cross-check via independent GH node sums (order 256).
    moments_report: dict[str, dict] = {}
    moments_ok = True
    for arm in ARMS:
        if arm == "S0":
            mean_a = mu_common.reshape(-1)
            var_a = mean_a.copy()
            mean_n = mean_a.copy()
            var_n = mean_a.copy()
            method = "exact_poisson"
        elif arm == "S1":
            mean_a = mu_common.reshape(-1)
            var_a = mean_a + mean_a * mean_a * np.maximum(np.expm1(v_eval.reshape(-1)), 0.0)
            mean_n = mean_a.copy()
            var_n = var_a.copy()
            method = "nb_moment_matched_closed_form"
        elif arm in ("S2", "S4_uncal"):
            lm = (LOG_DT + eta_eval).reshape(-1)
            vv = v_eval.reshape(-1)
            mean_a, var_a = _analytic_moments_from_logmean_v(lm, vv)
            mean_n, var_n = _moments_nodes(lm, vv, MOMENT_ORDER)
            method = f"gh_nodes_order_{MOMENT_ORDER}"
        else:
            lm = lm_s3_arr.reshape(-1)
            vv = v_s3_arr.reshape(-1)
            mean_a, var_a = _analytic_moments_from_logmean_v(lm, vv)
            mean_n, var_n = _moments_nodes(lm, vv, MOMENT_ORDER)
            method = f"gh_nodes_order_{MOMENT_ORDER}"
        mean_abs = float(np.max(np.abs(mean_n - mean_a)))
        var_abs = float(np.max(np.abs(var_n - var_a)))
        mean_rel = float(np.max(np.abs(mean_n - mean_a) / np.maximum(np.abs(mean_a), 1e-12)))
        var_rel = float(np.max(np.abs(var_n - var_a) / np.maximum(np.abs(var_a), 1e-12)))
        ok = bool(mean_rel <= MOMENT_TOL and var_rel <= MOMENT_TOL
                  and np.isfinite(mean_n).all() and np.isfinite(var_n).all())
        moments_report[arm] = {
            "method": method,
            "moment_order": int(MOMENT_ORDER) if arm in ("S2", "S3", "S4", "S4_uncal") else 0,
            "mean_abs_err": mean_abs,
            "mean_rel_err": mean_rel,
            "var_abs_err": var_abs,
            "var_rel_err": var_rel,
            "pass": ok,
        }
        moments_ok = moments_ok and ok

    # S3 mean preservation (S3 vs S2).
    mean_s2 = np.exp(np.clip((LOG_DT + eta_eval + 0.5 * v_eval), -745.0, 700.0)).reshape(-1)
    mean_s3 = np.exp(np.clip(lm_s3_arr + 0.5 * v_s3_arr, -745.0, 700.0)).reshape(-1)
    meanp_abs = float(np.max(np.abs(mean_s3 - mean_s2)))
    meanp_rel = float(np.max(np.abs(mean_s3 - mean_s2) / np.maximum(np.abs(mean_s2), 1e-12)))
    meanp_ok = bool(meanp_abs <= MEANP_TOL and meanp_rel <= MEANP_TOL)

    # NLL contrasts (positive means lower NLL for first arm).
    contrasts = {}
    for scope in ("all", "h4", "h8"):
        contrasts[scope] = {
            "S0_minus_S2": float(nll_adapted["S0"][scope] - nll_adapted["S2"][scope]),
            "S1_minus_S2": float(nll_adapted["S1"][scope] - nll_adapted["S2"][scope]),
            "S2_minus_S3": float(nll_adapted["S2"][scope] - nll_adapted["S3"][scope]),
            "S0_minus_S1": float(nll_adapted["S0"][scope] - nll_adapted["S1"][scope]),
        }

    gh_out = {}
    for arm in ARMS:
        g = arm_gh[arm]
        gh_out[arm] = {
            "method": g["method"],
            "logprob_order_used": int(g["logprob_order_used"]),
            "logprob_max_refine_diff": float(g["logprob_max_refine_diff"]),
            "logprob_converged": bool(g["logprob_converged"]),
            "tail_order_used": int(g["tail_order_used"]),
            "tail_max_refine_diff": float(g["tail_max_refine_diff"]),
            "tail_converged": bool(g["tail_converged"]),
        }

    quad_all_max = 0.0
    quad_details_ok = True
    for arm in ARMS:
        if quad_report[arm]["checked"]:
            quad_all_max = max(
                quad_all_max,
                quad_report[arm]["max_logprob_abs_diff"],
                quad_report[arm]["max_tail_abs_diff"],
            )
        quad_details_ok = quad_details_ok and bool(quad_report[arm]["pass"])
    quad_ok = bool(quad_ok and quad_details_ok)

    moments_all_rel = max(
        max(m["mean_rel_err"], m["var_rel_err"]) for m in moments_report.values()
    )
    archive_max_diff = max(d["max"] for d in archive_diff.values())

    cell = _base_doc("cell")
    cell.update({
        "animal": animal,
        "priority_animal": bool(animal in PRIORITY_ANIMALS),
        "protocol_info": proto_info,
        "p0d_protocol_checks": p0d_proto_checks,
        "p1_protocol_info": p1_info,
        "archives": {
            "p0b_cell_path": p0b_path,
            "p0b_cell_sha256": C.sha_file(p0b_path),
            "p1_cell_path": p1_path,
            "p1_cell_sha256": C.sha_file(p1_path),
            "p0b_params_sha256": p0b.get("params_sha256"),
            "p1_model_full": {
                "seed": p1_cell["model_full"]["seed"],
                "em_iterations": p1_cell["model_full"]["em_iterations"],
                "fit_loglik_laplace": p1_cell["model_full"]["fit_loglik_laplace"],
            },
        },
        "data_checks": data_checks,
        "repro": {
            "decoder_W_max_abs_diff": dec_diff_W,
            "decoder_a_max_abs_diff": dec_diff_a,
            "decoder_max_abs_diff": decoder_max_diff,
            "decoder_pass": bool(decoder_max_diff <= DECODER_REPRO_TOL),
            "s3": s_repro,
            "s3_pass": bool(s_repro_match),
            "filter_n_steps": n_steps,
        },
        "s3_calibration": s3_meta,
        "nll_adapted": nll_adapted,
        "nll_archive": nll_archive,
        "archive_diff": archive_diff,
        "contrasts": contrasts,
        "gh": gh_out,
        "gh_pass": bool(all(lp_convs) and all(tail_convs)),
        "tail_summary": tail_summary,
        "tail_pass": bool(tail_valid_ok and tail_conv_ok),
        "quad_crosscheck": {
            "n_worst_requested": int(QUAD_NWORST),
            "tol": float(QUAD_TOL),
            "arms": quad_report,
            "max_abs_diff": float(quad_all_max),
            "pass": bool(quad_ok),
        },
        "moments": {
            "moment_tol": float(MOMENT_TOL),
            "arms": moments_report,
            "max_rel_err": float(moments_all_rel),
            "pass": bool(moments_ok),
        },
        "mean_preserve": {
            "tol": float(MEANP_TOL),
            "max_abs_diff": meanp_abs,
            "max_rel_diff": meanp_rel,
            "pass": meanp_ok,
        },
        "archive_consistency": {
            "tol": float(ARCHIVE_TOL),
            "max_abs_diff": float(archive_max_diff),
            "pass": bool(archive_ok),
        },
        "all_finite": bool(C.all_finite(nll_adapted) and C.all_finite(nll_archive)
                           and bool(np.isfinite(arm_lp["S3"]).all())),
        "seconds": float(time.time() - t0),
    })
    return cell


def cmd_check(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    pd_checks = _verify_p0d_protocol(proto)
    ok = bool(info["pass"] and all(pd_checks.values()))
    print(json.dumps({"protocol": info, "p0d_protocol_checks": pd_checks, "pass": ok},
                     indent=1, sort_keys=True))
    if not ok:
        raise SystemExit(1)


def cmd_cell(args: argparse.Namespace) -> None:
    if args.animal not in ANIMALS:
        raise SystemExit(f"unknown animal: {args.animal}")
    out_path = _cell_path(args.animal)
    cell = _run_animal(args.animal)
    C.write_json(out_path, cell)
    print(json.dumps({
        "wrote": out_path,
        "animal": args.animal,
        "nll_adapted": cell["nll_adapted"],
        "archive_max_diff": cell["archive_consistency"]["max_abs_diff"],
        "quad_max_diff": cell["quad_crosscheck"]["max_abs_diff"],
        "mean_preserve": cell["mean_preserve"]["max_abs_diff"],
        "s3_match": cell["repro"]["s3_pass"],
        "seconds": cell["seconds"],
    }, indent=1, sort_keys=True))


def cmd_aggregate(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    pd_checks = _verify_p0d_protocol(proto)
    cells = {}
    for animal in ANIMALS:
        path = _cell_path(animal)
        if not (contract.ROOT / path).is_file():
            raise SystemExit(f"missing cell: {path}")
        cells[animal] = C.load_json(path)
    cohort_nll = {}
    for arm in ARMS:
        cohort_nll[arm] = {}
        for scope in ("all", "h4", "h8"):
            cohort_nll[arm][scope] = float(np.mean([cells[a]["nll_adapted"][arm][scope] for a in ANIMALS]))
    cohort_archive_nll = {}
    for arm in ARMS:
        cohort_archive_nll[arm] = {}
        for scope in ("all", "h4", "h8"):
            cohort_archive_nll[arm][scope] = float(np.mean([cells[a]["nll_archive"][arm][scope] for a in ANIMALS]))
    contrasts_mean = {}
    contrasts_by_animal = {}
    for scope in ("all", "h4", "h8"):
        keys = ("S0_minus_S2", "S1_minus_S2", "S2_minus_S3", "S0_minus_S1")
        contrasts_mean[scope] = {
            k: float(np.mean([cells[a]["contrasts"][scope][k] for a in ANIMALS])) for k in keys
        }
        contrasts_by_animal[scope] = {
            a: {k: float(cells[a]["contrasts"][scope][k]) for k in keys} for a in ANIMALS
        }
    archive_max = max(cells[a]["archive_consistency"]["max_abs_diff"] for a in ANIMALS)
    quad_max = max(cells[a]["quad_crosscheck"]["max_abs_diff"] for a in ANIMALS)
    moments_max = max(cells[a]["moments"]["max_rel_err"] for a in ANIMALS)
    meanp_max_abs = max(cells[a]["mean_preserve"]["max_abs_diff"] for a in ANIMALS)
    meanp_max_rel = max(cells[a]["mean_preserve"]["max_rel_diff"] for a in ANIMALS)
    decoder_max = max(cells[a]["repro"]["decoder_max_abs_diff"] for a in ANIMALS)
    s3_all_match = all(cells[a]["repro"]["s3_pass"] for a in ANIMALS)
    data_ok = all(all(cells[a]["data_checks"].values()) for a in ANIMALS)
    proto_ok = bool(info["pass"] and all(pd_checks.values())
                    and all(all(cells[a]["p0d_protocol_checks"].values()) for a in ANIMALS))
    gh_ok = all(cells[a]["gh_pass"] for a in ANIMALS)
    tail_ok = all(cells[a]["tail_pass"] for a in ANIMALS)
    quad_ok = all(cells[a]["quad_crosscheck"]["pass"] for a in ANIMALS) and quad_max <= QUAD_TOL
    moment_ok = all(cells[a]["moments"]["pass"] for a in ANIMALS) and moments_max <= MOMENT_TOL
    meanp_ok = all(cells[a]["mean_preserve"]["pass"] for a in ANIMALS) \
        and meanp_max_abs <= MEANP_TOL and meanp_max_rel <= MEANP_TOL
    archive_ok = all(cells[a]["archive_consistency"]["pass"] for a in ANIMALS) \
        and archive_max <= ARCHIVE_TOL
    repro_ok = bool(s3_all_match and decoder_max <= DECODER_REPRO_TOL)
    fin_ok = all(bool(cells[a]["all_finite"]) and bool(C.all_finite(cells[a])) for a in ANIMALS)
    gates = {
        "G-PROTO": bool(proto_ok),
        "G-DATA": bool(data_ok),
        "G-QUAD": bool(gh_ok),
        "G-QUAD-XCHECK": bool(quad_ok),
        "G-TAIL": bool(tail_ok),
        "G-MOMENT": bool(moment_ok),
        "G-MEANP": bool(meanp_ok),
        "G-ARCHIVE": bool(archive_ok),
        "G-REPRO": bool(repro_ok),
        "G-FIN": bool(fin_ok),
    }
    all_ok = all(gates.values())
    score = _base_doc("score")
    score.update({
        "n_animals": len(ANIMALS),
        "animals": list(ANIMALS),
        "priority_animals": list(PRIORITY_ANIMALS),
        "protocol_info": info,
        "p0d_protocol_checks": pd_checks,
        "cells": {
            a: {
                "path": _cell_path(a),
                "sha256": C.sha_file(_cell_path(a)),
                "seconds": float(cells[a]["seconds"]),
            } for a in ANIMALS
        },
        "cohort_nll_adapted": cohort_nll,
        "cohort_nll_archive": cohort_archive_nll,
        "contrasts_mean": contrasts_mean,
        "contrasts_by_animal": contrasts_by_animal,
        "s3_selected_by_animal": {
            a: cells[a]["s3_calibration"]["s_selected_by_probe"] for a in ANIMALS
        },
        "summary": {
            "archive_max_abs_diff": float(archive_max),
            "quad_crosscheck_max_abs_diff": float(quad_max),
            "moments_max_rel_err": float(moments_max),
            "mean_preserve_max_abs_diff": float(meanp_max_abs),
            "mean_preserve_max_rel_diff": float(meanp_max_rel),
            "decoder_max_abs_diff": float(decoder_max),
            "s3_all_match": bool(s3_all_match),
            "s3_selected_match_count": int(sum(cells[a]["repro"]["s3_pass"] for a in ANIMALS)),
            "gh_all_converged": bool(gh_ok),
            "tail_all_converged_valid": bool(tail_ok),
        },
        "thresholds": {
            "gh_convergence_logprob_tol": float(GH_LP_TOL),
            "gh_convergence_tail_tol": float(GH_TAIL_TOL),
            "quad_crosscheck_tol": float(QUAD_TOL),
            "moment_tol": float(MOMENT_TOL),
            "mean_preserve_tol": float(MEANP_TOL),
            "archive_nll_tol": float(ARCHIVE_TOL),
        },
        "gates": gates,
        "all_gates": bool(all_ok),
        "verdict": "PASS" if all_ok else "FAIL",
    })
    C.write_json(SCORE_PATH, score)
    print(json.dumps({"wrote": SCORE_PATH, "gates": gates, "verdict": score["verdict"]},
                     indent=1, sort_keys=True))


def cmd_validate(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    pd_checks = _verify_p0d_protocol(proto)
    score = C.load_json(SCORE_PATH)
    out = _base_doc("validation")
    checks = {
        "protocol": info["pass"],
        "p0d_protocol": all(pd_checks.values()),
        "score_schema": score.get("schema") == SCORE_SCHEMA,
        "scored_false": score.get("scored") is False,
        "promotion_none": score.get("promotion") == "none",
        "finite": bool(C.all_finite(score)),
        "cells_present": all((contract.ROOT / score["cells"][a]["path"]).is_file() for a in ANIMALS),
        "cell_shas": all(C.sha_file(score["cells"][a]["path"]) == score["cells"][a]["sha256"]
                         for a in ANIMALS),
        "m6_frozen": C.sha_file("experiments/magi_hg_round/m6_plds.py") == M6_FROZEN_SHA,
        "gate_vector_present": all(k in score["gates"] for k in GATES),
        "recompute_gates": bool(score["all_gates"] == all(score["gates"].values())
                                and score["verdict"] == ("PASS" if score["all_gates"] else "FAIL")),
    }
    cell_ok = True
    for a in ANIMALS:
        c = C.load_json(score["cells"][a]["path"])
        if c.get("scored") is not False or c.get("promotion") != "none":
            cell_ok = False
        if not C.all_finite(c):
            cell_ok = False
    checks["cells_scored_false_promotion_none_finite"] = cell_ok
    out.update({"checks": checks, "pass": bool(all(checks.values()))})
    C.write_json(VALIDATION_PATH, out)
    print(json.dumps(C.json_native(out), indent=1, sort_keys=True))
    if not out["pass"]:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    pcell = sub.add_parser("cell")
    pcell.add_argument("--animal", required=True)
    sub.add_parser("aggregate")
    sub.add_parser("validate")
    args = ap.parse_args()
    {"check": cmd_check, "cell": cmd_cell, "aggregate": cmd_aggregate,
     "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    main()
