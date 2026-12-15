"""Pre-registered HNU1-R-Audit analysis model: session-order, scorer causality, donor dependence, extraction fidelity."""
from __future__ import annotations

from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import binomtest, rankdata, skew, spearmanr

from . import hnu1_r_score as hrs

ROOT = Path(__file__).resolve().parents[2]
AUDIT_SPEC_REL = "docs/MAGI_HG_HNU1_R_AUDIT.zh-CN.md"
HNU1_PROTOCOL_REL = "results/magi_hg/hnu1_r_v1_protocol.json"
HNU1_MANIFEST_REL = "results/magi_hg/hnu1_r_v1_manifest.json"
HNU1_PROTOCOL_SHA256 = "ff0aad87103e4b3c34aa9162861569270fd1ffb2613c695fa12783fb139bc9af"
HNU1_MANIFEST_SHA256 = "710fc6e1660609c929f75926ca8af3f5866a29dd35856e0e0b2026c097965ec0"
AUDIT_SPEC_SHA256 = "12f316b5eb6138b3cd5335d171109cd071c553e53ff88cd4a36224c228b6067a"

G1C_LITERATURE_ANCHOR = {
    "status": "FINAL",
    "verified_utc": "2026-12-16",
    "verified_before_freeze": True,
    "sources": [
        {
            "citation": "Chen et al. 2015, PLoS ONE 10(12):e0144973, PMC4694646",
            "title": "Individual Variability and Test-Retest Reliability Revealed by Ten Repeated Resting-State Brain Scans over One Month",
            "quote": "each participant [underwent] an rfMRI scanning session every 2-3 days, resulting in ten repeated measurements",
        },
        {
            "citation": "CoRR official HNU-1 data description (fcon_1000.projects.nitrc.org/indi/CoRR/html/hnu_1.html)",
            "quote": "ten scans across one month, one scan every [2-3 days]",
        },
    ],
    "excerpt_from_spec": (
        "(i) Chen et al. 2015, PLoS ONE 10(12):e0144973「Individual Variability and Test-Retest Reliability Revealed by Ten Repeated "
        "Resting-State Brain Scans over One Month」（PMC4694646）明确描述 \"each participant [underwent] an rfMRI scanning session "
        "every 2–3 days, resulting in ten repeated measurements\" —— 一月纵向设计、会话间隔 2–3 天；"
        "(ii) CoRR 官方 HNU 数据描述（fcon_1000.projects.nitrc.org/indi/CoRR/html/hnu_1.html）同述 \"ten scans across one month, "
        "one scan every [2–3 days]\"。论文全文按 scan/session 编号 1..10 叙述并以编号序做重测信度分析（未见任何编号乱序提示）；"
        "BIDS 发布版扫描文件名 ses-1..ses-10 继承该编号。"
    ),
    "conclusion": (
        "文献旁证支持 ses-编号即采集时序（弱证据——协议级设计描述，非逐扫描时间戳），编号乱序需假设发布管线额外重排，无动机与证据。"
    ),
    "participates_in_gate": False,
}

PERM_N = 1000
G1A_SEED = 20261294
G1B_SEED = 20261295
G3_PERM_SEED = 20261296

G1_METRICS = ("fd_mean", "tsnr_mriqc", "causal_tsnr_median", "covered_parcels_ge5vox")

DEFAULT_G1_CONFIG = {
    "metrics": list(G1_METRICS),
    "g1a_abs_rho_min": 0.3,
    "g1a_perm_p_max": 0.01,
    "g1b_perm_p_max": 0.05,
    "n_perm": PERM_N,
    "g1a_seed": G1A_SEED,
    "g1b_seed": G1B_SEED,
    "g1a_statistic": "within-subject z-scored metric pooled over complete subjects (30x10), Spearman against session index 1..10; permutation shuffles session labels independently within each subject (1000 draws), two-sided p; also reports subject-mean session-index Spearman, per-subject Spearman signs and two-sided binomial sign test.",
    "g1b_statistic": "per-subject AR(1) innovation correlation matrices (scorer _fit_session_ar1_corr), pairwise Frobenius distances; statistic = mean adjacent (distance 1) minus mean nonadjacent (distance >=2), averaged over subjects; within-subject independent session-label permutation 1000 draws, one-sided p (adjacent closer => negative contrast).",
}

DEFAULT_G2_CONFIG = {
    "g2a": {
        "seed": 20261297,
        "parcels": 6,
        "T": 80,
        "budget_tr": 20,
        "eval_origins": [30, 40, 50],
        "h_tr": 2,
        "nu_grid": [4.0, 16.0, 60.0],
        "scale_bounds": [0.1, 10.0],
        "marker_constant": 3.14159,
    },
    "g2b": {
        "seed": 20261298,
        "parcels": 5,
        "T": 140,
        "budget_tr": 150,
        "eval_origins": [150, 175],
        "h_tr": 4,
        "nu_grid": [4.0, 16.0, 60.0],
        "scale_bounds": [0.1, 10.0],
        "prefix_end": 120,
        "calibration_origins": [60, 90, 120],
        "earliest_eval_origin": 150,
    },
    "g2c": {
        "seed": 20261299,
        "parcels": 6,
        "T": 80,
        "budget_tr": 20,
        "o_t": 30,
        "h_tr": 4,
        "ctx_tr": 27,
        "probe_ctx_tr": 999,
    },
    "g2d": {
        "seed": 20261300,
        "parcels": 8,
        "draw_pairs": 8,
        "h_tr": 4,
        "s_idx": 0,
        "t_idx": 1,
        "k_hist": 4,
        "b_s": 120,
        "o_t": 150,
        "nu_a": 6.0,
        "nu_b": 16.0,
    },
}

DEFAULT_G3_CONFIG = {
    "family": "H1_student_t_cv",
    "base_cov": "corr_swap",
    "k_hist": 4,
    "budget_s": 120,
    "min_subjects": 4,
    "g3a_max_influence_share": 0.20,
    "g3b_abs_rho_min": 0.40,
    "g3b_perm_p_max": 0.05,
    "g3c_rho_min": 0.40,
    "g3c_perm_p_max": 0.05,
    "n_perm": PERM_N,
    "perm_seed": G3_PERM_SEED,
    "subjects": "unseen_primary_completed",
    "budget_note": "Pre-registered downsampled single-cell replay: K=4, B=120s, H1_student_t_cv, corr_swap donor scoring over shared_eval_origins x target_sessions.",
    "g3a_influence_definition": "loo_effect_d = mean_over_receivers(mean_over_donors_except_d_if_applicable(joint_nll)) - global_equal_weight_mean_corr_swap_joint_nll; influence_share_d = |loo_effect_d| / sum_j |loo_effect_j|; flag if max share > 0.20.",
    "g3b_definition": "donor QC = mean over K=4 history sessions of fd_mean, tsnr_mriqc, causal_tsnr_median; Spearman(qc, donor_advantage=loo_effect and |loo_effect|) with 1000 global donor-label permutations; flag if |rho|>0.40 and two-sided perm p<0.05 for either.",
    "g3c_definition": "pair-level Spearman(Frobenius||R_receiver-R_donor||, joint_nll(receiver,donor)) over ordered pairs, within-receiver donor-label permutation one-sided positive p; flag if rho>0.40 and p<0.05.",
}

DEFAULT_G4_CONFIG = {
    "min_covered_parcels_ge5vox": 95,
    "min_epi0_dice_after": 0.75,
    "max_subject_median_dice_drop": 0.10,
    "require_dice_after_ge_before": True,
    "min_clean_trs": 279,
    "stream_sha_receipts_expected": True,
}

REQUIRED_SESSION_META = (
    "shape",
    "epi0_dice_before",
    "epi0_dice_after",
    "covered_parcels_ge5vox",
    "fd_mean",
    "tsnr_mriqc",
    "dummy_trs",
    "causal_tsnr_median",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float(default)
    return v if math.isfinite(v) else float(default)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - np.mean(x)
    y = y - np.mean(y)
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if den <= 1e-18:
        return 0.0
    return float(np.sum(x * y) / den)


def _rank_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    return _pearson(rankdata(x), rankdata(y))


def _source_search(obj, patterns: dict[str, str]) -> dict[str, list[int]]:
    """Return absolute line numbers matching regex patterns in an object's source."""
    lines, start = inspect.getsourcelines(obj)
    found: dict[str, list[int]] = {}
    for name, pat in patterns.items():
        rx = re.compile(pat.replace(" ", r"\s*"))
        found[name] = [start + i for i, line in enumerate(lines) if rx.search(line)]
    return found


# ---------------------------------------------------------------------------
# Cache loading helpers
# ---------------------------------------------------------------------------


def read_meta(cache_dir: Path, sub: str) -> dict:
    return json.loads((Path(cache_dir) / f"{sub}_meta.json").read_text(encoding="utf-8"))


def _meta_has_complete_sessions(meta: dict, expected_sessions: list[str]) -> bool:
    if not bool(meta.get("complete")):
        return False
    sessions = meta.get("sessions", {})
    if not isinstance(sessions, dict):
        return False
    return all(ses in sessions for ses in expected_sessions)


def completed_subjects(cache_dir: Path, subjects: list[str], expected_sessions: list[str]) -> dict:
    complete: list[str] = []
    missing: list[str] = []
    corrupt: list[dict] = []
    for sub in subjects:
        npz_p = Path(cache_dir) / f"{sub}.npz"
        meta_p = Path(cache_dir) / f"{sub}_meta.json"
        if not npz_p.exists() or not meta_p.exists():
            missing.append(sub)
            continue
        try:
            meta = read_meta(cache_dir, sub)
        except Exception as exc:  # pragma: no cover - defensive on corrupt json
            corrupt.append({"subject": sub, "code": "meta_json_unreadable", "detail": str(exc)})
            continue
        if not _meta_has_complete_sessions(meta, expected_sessions):
            corrupt.append({"subject": sub, "code": "meta_incomplete_or_sessions_missing", "detail": sorted(meta.get("sessions", {}))})
            continue
        complete.append(sub)
    return {"complete": complete, "missing": missing, "corrupt": corrupt}


def load_subject_timeseries(
    cache_dir: Path,
    sub: str,
    expected_sessions: list[str],
    *,
    verify_sha: bool = True,
    enforce_coverage: bool = False,
) -> dict:
    """Load one subject cache with dummy TRs removed (mirrors scorer slicing ts_raw[dtr:])."""
    meta = read_meta(cache_dir, sub)
    npz_p = Path(cache_dir) / f"{sub}.npz"
    if verify_sha and _file_sha256(npz_p) != meta["npz_sha256"]:
        raise ValueError(f"Corrupt .npz checksum for {sub}")
    ts_map: dict[str, np.ndarray] = {}
    fd_map: dict[str, float] = {}
    tsnr_causal_map: dict[str, float] = {}
    tsnr_mriqc_map: dict[str, float] = {}
    with np.load(npz_p) as zf:
        for ses in expected_sessions:
            sm = meta["sessions"][ses]
            if enforce_coverage and int(sm["covered_parcels_ge5vox"]) < 95:
                raise ValueError(f"Low parcel coverage for {sub} {ses}: {sm['covered_parcels_ge5vox']}")
            dtr = int(sm["dummy_trs"])
            ts_raw = np.asarray(zf[ses], dtype=np.float64)
            if dtr < 0 or dtr >= ts_raw.shape[0]:
                raise ValueError(f"Invalid dummy_trs={dtr} for {sub} {ses} T={ts_raw.shape[0]}")
            ts_map[ses] = ts_raw[dtr:]
            fd_map[ses] = float(sm["fd_mean"])
            tsnr_causal_map[ses] = float(sm["causal_tsnr_median"])
            tsnr_mriqc_map[ses] = float(sm["tsnr_mriqc"])
    return {
        "meta": meta,
        "ts": ts_map,
        "fd": fd_map,
        "tsnr": tsnr_causal_map,
        "tsnr_mriqc": tsnr_mriqc_map,
    }


# ---------------------------------------------------------------------------
# G1: session-order indirect evidence
# ---------------------------------------------------------------------------


def analyze_g1a_metric(
    values: np.ndarray,
    n_sessions: int,
    n_perm: int,
    seed: int,
    abs_rho_min: float = 0.3,
    perm_p_max: float = 0.01,
) -> dict:
    """Within-subject standardized pooled Spearman(SessionIndex, metric) + within-subject session-label permutation."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != n_sessions or values.shape[0] == 0:
        return {
            "n_subjects": 0,
            "n_sessions": int(n_sessions),
            "degenerate": True,
            "primary_rho": 0.0,
            "primary_perm_p": 1.0,
            "session_mean_rho": 0.0,
            "session_mean_perm_p": 1.0,
            "per_subject_rho_mean": 0.0,
            "per_subject_rho_min": 0.0,
            "per_subject_rho_max": 0.0,
            "per_subject_positive": 0,
            "per_subject_negative": 0,
            "per_subject_zero": 0,
            "sign_test_p": 1.0,
            "supported": False,
        }
    n_sub = values.shape[0]
    means = np.mean(values, axis=1, keepdims=True)
    stds = np.std(values, axis=1, keepdims=True)
    z = np.zeros_like(values)
    nonconst = (stds > 1e-15).ravel()
    if np.any(nonconst):
        z[nonconst] = (values[nonconst] - means[nonconst]) / stds[nonconst]

    session_idx = np.tile(np.arange(n_sessions, dtype=np.float64), n_sub)
    rank_x = rankdata(session_idx)
    z_flat = z.reshape(-1)
    all_zero = bool(np.all(z_flat == 0.0))
    obs_primary = 0.0 if all_zero else _rank_spearman(session_idx, z_flat)

    session_mean_obs = np.mean(z, axis=0)
    obs_smean = _rank_spearman(np.arange(n_sessions, dtype=np.float64), session_mean_obs)

    per_subject = []
    for i in range(n_sub):
        if stds[i, 0] <= 1e-15:
            per_subject.append(0.0)
        else:
            rho_i = _rank_spearman(np.arange(n_sessions, dtype=np.float64), values[i])
            per_subject.append(float(rho_i))
    per_subject = np.asarray(per_subject, dtype=np.float64)
    pos = int(np.sum(per_subject > 1e-12))
    neg = int(np.sum(per_subject < -1e-12))
    zero = int(n_sub - pos - neg)
    sign_p = float(binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0

    rng = np.random.default_rng(int(seed))
    perm_primary = np.zeros(n_perm, dtype=np.float64)
    perm_smean = np.zeros(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        shuffled = rng.permuted(z, axis=1)
        flat = shuffled.reshape(-1)
        if np.all(flat == 0.0):
            perm_primary[p_i] = 0.0
        else:
            perm_primary[p_i] = _pearson(rank_x, rankdata(flat))
        sm = np.mean(shuffled, axis=0)
        if np.std(sm) <= 1e-15:
            perm_smean[p_i] = 0.0
        else:
            perm_smean[p_i] = _rank_spearman(np.arange(n_sessions, dtype=np.float64), sm)

    p_primary = float((1 + np.sum(np.abs(perm_primary) >= abs(obs_primary) - 1e-12)) / (n_perm + 1))
    p_smean = float((1 + np.sum(np.abs(perm_smean) >= abs(obs_smean) - 1e-12)) / (n_perm + 1))
    supported = bool((abs(obs_primary) > abs_rho_min) and (p_primary < perm_p_max))
    return {
        "n_subjects": int(n_sub),
        "n_sessions": int(n_sessions),
        "degenerate": bool(all_zero),
        "primary_rho": _safe_float(obs_primary),
        "primary_perm_p": _safe_float(p_primary, 1.0),
        "session_mean_rho": _safe_float(obs_smean),
        "session_mean_perm_p": _safe_float(p_smean, 1.0),
        "per_subject_rho_mean": _safe_float(np.mean(per_subject)),
        "per_subject_rho_min": _safe_float(np.min(per_subject)),
        "per_subject_rho_max": _safe_float(np.max(per_subject)),
        "per_subject_positive": pos,
        "per_subject_negative": neg,
        "per_subject_zero": zero,
        "sign_test_p": _safe_float(sign_p, 1.0),
        "thresholds": {"abs_rho_min": float(abs_rho_min), "perm_p_max": float(perm_p_max)},
        "supported": supported,
    }


def analyze_g1a(
    metas_by_sub: dict[str, dict],
    subjects: list[str],
    sessions: list[str],
    metrics: list[str],
    n_perm: int,
    seed: int,
    abs_rho_min: float = 0.3,
    perm_p_max: float = 0.01,
) -> dict:
    per_metric: dict[str, dict] = {}
    usable_subjects: list[str] = []
    for sub in subjects:
        meta = metas_by_sub.get(sub)
        if meta is None:
            continue
        if all(ses in meta.get("sessions", {}) for ses in sessions):
            usable_subjects.append(sub)
    for idx, metric in enumerate(metrics):
        rows = []
        for sub in usable_subjects:
            sm = metas_by_sub[sub]["sessions"]
            try:
                row = [float(sm[ses][metric]) for ses in sessions]
            except (KeyError, TypeError, ValueError):
                row = []
            if len(row) == len(sessions) and all(math.isfinite(v) for v in row):
                rows.append(row)
        vals = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(sessions)), dtype=np.float64)
        per_metric[metric] = analyze_g1a_metric(
            vals,
            n_sessions=len(sessions),
            n_perm=int(n_perm),
            seed=int(seed) + idx,
            abs_rho_min=float(abs_rho_min),
            perm_p_max=float(perm_p_max),
        )
    supported_metrics = [m for m, r in per_metric.items() if r["supported"]]
    return {
        "metrics": per_metric,
        "supported_metrics": supported_metrics,
        "trend_supported": bool(len(supported_metrics) > 0),
        "n_complete_subjects": len(usable_subjects),
        "n_expected_subjects": len(subjects),
        "n_sessions": len(sessions),
        "n_perm": int(n_perm),
        "seed": int(seed),
        "thresholds": {"abs_rho_min": float(abs_rho_min), "perm_p_max": float(perm_p_max)},
    }


def _frobenius_distance_matrix(mats: list[np.ndarray]) -> np.ndarray:
    n = len(mats)
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(mats[i] - mats[j], ord="fro"))
            dist[i, j] = d
            dist[j, i] = d
    return dist


def _adjacency_contrast(dist: np.ndarray, perm: np.ndarray | None = None) -> float:
    if perm is not None:
        dist = dist[np.ix_(perm, perm)]
    n = dist.shape[0]
    adj = [dist[i, i + 1] for i in range(n - 1)]
    non = [dist[i, j] for i in range(n) for j in range(i + 2, n)]
    return float(np.mean(adj) - np.mean(non))


def analyze_g1b_from_corr_matrices(
    corr_by_subject: dict[str, list[np.ndarray]],
    n_perm: int,
    seed: int,
    perm_p_max: float = 0.05,
) -> dict:
    dists = {sub: _frobenius_distance_matrix(mats) for sub, mats in corr_by_subject.items() if len(mats) >= 3}
    if not dists:
        return {
            "n_subjects": 0,
            "statistic_mean_adj_minus_nonadj": 0.0,
            "mean_adjacent_distance": 0.0,
            "mean_nonadjacent_distance": 0.0,
            "per_subject_contrast": {},
            "perm_p_one_sided": 1.0,
            "perm_p_two_sided": 1.0,
            "direction_supports_adjacency": False,
            "supported": False,
        }
    subs = sorted(dists)
    per_sub_contrast: dict[str, float] = {}
    per_sub_adj: dict[str, float] = {}
    per_sub_non: dict[str, float] = {}
    obs_vals = []
    for sub in subs:
        D = dists[sub]
        n = D.shape[0]
        adj = [D[i, i + 1] for i in range(n - 1)]
        non = [D[i, j] for i in range(n) for j in range(i + 2, n)]
        per_sub_adj[sub] = float(np.mean(adj))
        per_sub_non[sub] = float(np.mean(non))
        per_sub_contrast[sub] = float(per_sub_adj[sub] - per_sub_non[sub])
        obs_vals.append(per_sub_contrast[sub])
    obs = float(np.mean(obs_vals))
    rng = np.random.default_rng(int(seed))
    perm_stats = np.empty(int(n_perm), dtype=np.float64)
    for p_i in range(int(n_perm)):
        vals = []
        for sub in subs:
            D = dists[sub]
            perm = rng.permutation(D.shape[0])
            vals.append(_adjacency_contrast(D, perm))
        perm_stats[p_i] = float(np.mean(vals))
    p_one = float((1 + np.sum(perm_stats <= obs + 1e-12)) / (n_perm + 1))
    p_two = float((1 + np.sum(np.abs(perm_stats) >= abs(obs) - 1e-12)) / (n_perm + 1))
    return {
        "n_subjects": len(subs),
        "statistic_mean_adj_minus_nonadj": _safe_float(obs),
        "mean_adjacent_distance": _safe_float(np.mean(list(per_sub_adj.values()))),
        "mean_nonadjacent_distance": _safe_float(np.mean(list(per_sub_non.values()))),
        "per_subject_contrast": {k: _safe_float(v) for k, v in per_sub_contrast.items()},
        "perm_p_one_sided": _safe_float(p_one, 1.0),
        "perm_p_two_sided": _safe_float(p_two, 1.0),
        "direction_supports_adjacency": bool(obs < 0.0),
        "supported": bool(p_one < float(perm_p_max)),
        "thresholds": {"perm_p_max": float(perm_p_max)},
        "n_perm": int(n_perm),
        "seed": int(seed),
    }


def analyze_g1b(
    cache_dir: Path,
    subjects: list[str],
    sessions: list[str],
    hnu1_protocol: dict,
    n_perm: int,
    seed: int,
    perm_p_max: float = 0.05,
) -> dict:
    design = hnu1_protocol["design"]
    ridge = float(design["ar_ridge"])
    shrink = float(design["corr_shrinkage"])
    corr_by_subject: dict[str, list[np.ndarray]] = {}
    load_issues: list[dict] = []
    for sub in subjects:
        try:
            loaded = load_subject_timeseries(cache_dir, sub, sessions, verify_sha=True, enforce_coverage=False)
            mats = [hrs._fit_session_ar1_corr(loaded["ts"][ses], ridge=ridge, shrink=shrink) for ses in sessions]
            corr_by_subject[sub] = mats
        except Exception as exc:
            load_issues.append({"subject": sub, "code": "load_or_ar1_failed", "detail": str(exc)})
    out = analyze_g1b_from_corr_matrices(corr_by_subject, n_perm=n_perm, seed=seed, perm_p_max=perm_p_max)
    out["n_complete_subjects"] = len(corr_by_subject)
    out["n_expected_subjects"] = len(subjects)
    out["load_issues"] = load_issues
    return out


def run_g1(cache_dir: Path, audit_protocol: dict, hnu1_protocol: dict) -> dict:
    cfg = audit_protocol["gates"]["G1"]
    cohort = hnu1_protocol["cohort"]
    subjects = list(cohort["unseen_primary_subjects"]) + list(cohort["dev_subjects_excluded_from_primary"])
    sessions = list(cohort["history_sessions_ordered"]) + list(cohort["target_sessions"])
    metas: dict[str, dict] = {}
    missing: list[str] = []
    for sub in subjects:
        mp = Path(cache_dir) / f"{sub}_meta.json"
        if not mp.exists():
            missing.append(sub)
            continue
        try:
            meta = read_meta(cache_dir, sub)
        except Exception:
            missing.append(sub)
            continue
        if not _meta_has_complete_sessions(meta, sessions):
            missing.append(sub)
            continue
        metas[sub] = meta

    g1a = analyze_g1a(
        metas,
        [s for s in subjects if s in metas],
        sessions,
        list(cfg.get("metrics", G1_METRICS)),
        n_perm=int(cfg["n_perm"]),
        seed=int(cfg["g1a_seed"]),
        abs_rho_min=float(cfg["g1a_abs_rho_min"]),
        perm_p_max=float(cfg["g1a_perm_p_max"]),
    )
    g1b = analyze_g1b(
        cache_dir,
        [s for s in subjects if s in metas],
        sessions,
        hnu1_protocol,
        n_perm=int(cfg["n_perm"]),
        seed=int(cfg["g1b_seed"]),
        perm_p_max=float(cfg["g1b_perm_p_max"]),
    )
    complete_all = len(metas) == len(subjects) and len(g1b.get("load_issues", [])) == 0
    if not complete_all:
        status = "undetermined"
        reason = "incomplete_cache"
    elif g1a["trend_supported"] or g1b["supported"]:
        status = "pass"
        reason = "indirect_order_signal_detected"
    else:
        status = "undetermined"
        reason = "no_monotonic_or_adjacency_signal"
    g1c = {
        "status": "FINAL",
        "note": "literature anchor finalized by parent agent 2026-12-16; side evidence only, not used for gate decision.",
        "literature_anchor": dict(G1C_LITERATURE_ANCHOR),
    }
    return {
        "status": status,
        "reason": reason,
        "complete_cohort": bool(complete_all),
        "n_expected_subjects": len(subjects),
        "n_complete_subjects": len(metas),
        "missing_subjects": missing,
        "g1a": g1a,
        "g1b": g1b,
        "g1c": g1c,
    }


# ---------------------------------------------------------------------------
# G2: causal-split consistency (static review + numeric replay)
# ---------------------------------------------------------------------------


def _fit_records(records: dict[str, list[dict]], nu_grid: list[float], scale_bounds: list[float] | tuple[float, float], dim: float) -> dict:
    s_lo, s_hi = float(scale_bounds[0]), float(scale_bounds[1])
    out: dict[str, dict[str, float]] = {}
    for bkey in ("local", "corr_own"):
        recs = records[bkey]
        best_nll = float("inf")
        best_pair = (float(nu_grid[0]), 1.0)
        for nu_v in nu_grid:
            nu_f = float(nu_v)
            c0 = gammaln(0.5 * nu_f) - gammaln(0.5 * (nu_f + dim)) + 0.5 * dim * math.log(nu_f * math.pi)

            def _sc_obj(log_s: float) -> float:
                sc = float(np.clip(math.exp(float(log_s)), s_lo, s_hi))
                h_sc = 0.5 * dim * math.log(sc)
                tot = 0.0
                for r in recs:
                    tot += (c0 + r["half_logdet"] + h_sc + 0.5 * (nu_f + dim) * math.log1p((r["q_form"] / sc) / nu_f)) / dim
                return tot / float(len(recs))

            res = minimize(
                lambda x: _sc_obj(x[0]),
                x0=np.array([0.0]),
                bounds=[(math.log(s_lo), math.log(s_hi))],
                method="L-BFGS-B",
            )
            if float(res.fun) < best_nll:
                best_nll = float(res.fun)
                best_pair = (nu_f, float(np.clip(math.exp(float(res.x[0])), s_lo, s_hi)))
        out[bkey] = {"nu": best_pair[0], "scale": best_pair[1]}
    return out


def replay_h1_calibration(
    hist_sessions: list[np.ndarray],
    budget_tr: int,
    eval_origins: list[int],
    h_tr: int,
    ridge: float,
    shrink: float,
    nu_grid: list[float],
    scale_bounds: list[float],
    *,
    leaky_with_self: bool = False,
    return_details: bool = False,
) -> dict:
    """Independent reference replay of hnu1_r_score._fit_h1_student_t_causal with explicit LOO bookkeeping."""
    k_hist = len(hist_sessions)
    records: dict[str, list[dict]] = {"local": [], "corr_own": []}
    details: list[dict] = []
    p_len = hist_sessions[0].shape[1]
    dim = float(h_tr * p_len)

    if k_hist >= 2:
        hist_corrs = [hrs._fit_session_ar1_corr(s, ridge=ridge, shrink=shrink) for s in hist_sessions]
        for h_idx, s_clean in enumerate(hist_sessions):
            if leaky_with_self:
                r_own_loo = np.mean(hist_corrs, axis=0)
            else:
                r_own_loo = np.mean([hist_corrs[j] for j in range(k_hist) if j != h_idx], axis=0)
            for o_t in eval_origins:
                loc = hrs._fit_local_prefix_window(s_clean, o_t, budget_tr, h_tr=h_tr, ridge=ridge, shrink=shrink)
                q_loc = (loc["s_loc"][:, None] * loc["r_loc"]) * loc["s_loc"][None, :]
                r_adapt = 0.5 * loc["r_loc"] + 0.5 * r_own_loo
                q_own = (loc["s_loc"][:, None] * r_adapt) * loc["s_loc"][None, :]
                for bkey, q_b in (("local", q_loc), ("corr_own", q_own)):
                    chol = np.linalg.cholesky(0.5 * (q_b + q_b.T) + 1e-8 * np.eye(p_len))
                    white = np.linalg.solve(chol, loc["innov"].T)
                    rec = {
                        "q_form": float(np.sum(white * white)),
                        "half_logdet": float(h_tr * np.sum(np.log(np.diag(chol)))),
                    }
                    records[bkey].append(rec)
                    if return_details:
                        details.append(
                            {
                                "bkey": bkey,
                                "h_idx": int(h_idx),
                                "origin": int(o_t),
                                "q_form": rec["q_form"],
                                "half_logdet": rec["half_logdet"],
                                "r_own_loo": None if bkey == "local" else r_own_loo,
                                "q": q_b,
                                "loc": loc,
                            }
                        )
    else:
        s_clean = hist_sessions[0]
        r_own_sub = hrs._fit_session_ar1_corr(s_clean[:120], ridge=ridge, shrink=shrink)
        sub_b = min(int(budget_tr), 60)
        for o_t in (60, 90, 120):
            loc = hrs._fit_local_prefix_window(s_clean, o_t, sub_b, h_tr=h_tr, ridge=ridge, shrink=shrink)
            q_loc = (loc["s_loc"][:, None] * loc["r_loc"]) * loc["s_loc"][None, :]
            r_adapt = 0.5 * loc["r_loc"] + 0.5 * r_own_sub
            q_own = (loc["s_loc"][:, None] * r_adapt) * loc["s_loc"][None, :]
            for bkey, q_b in (("local", q_loc), ("corr_own", q_own)):
                chol = np.linalg.cholesky(0.5 * (q_b + q_b.T) + 1e-8 * np.eye(p_len))
                white = np.linalg.solve(chol, loc["innov"].T)
                rec = {
                    "q_form": float(np.sum(white * white)),
                    "half_logdet": float(h_tr * np.sum(np.log(np.diag(chol)))),
                }
                records[bkey].append(rec)
                if return_details:
                    details.append(
                        {
                            "bkey": bkey,
                            "h_idx": 0,
                            "origin": int(o_t),
                            "q_form": rec["q_form"],
                            "half_logdet": rec["half_logdet"],
                            "r_own_loo": None if bkey == "local" else r_own_sub,
                            "q": q_b,
                            "loc": loc,
                        }
                    )
    return {
        "params": _fit_records(records, nu_grid, scale_bounds, dim),
        "records": records,
        "details": details if return_details else None,
        "dim": dim,
    }


def _max_param_diff(a: dict, b: dict) -> float:
    diffs = []
    for key in ("local", "corr_own"):
        for sub_key in ("nu", "scale"):
            diffs.append(abs(float(a[key][sub_key]) - float(b[key][sub_key])))
    return float(max(diffs)) if diffs else 0.0


def _max_record_diff(recs_a: list[dict], recs_b: list[dict]) -> float:
    if len(recs_a) != len(recs_b):
        return float("inf")
    vals = []
    for ra, rb in zip(recs_a, recs_b):
        vals.append(abs(ra["q_form"] - rb["q_form"]))
        vals.append(abs(ra["half_logdet"] - rb["half_logdet"]))
    return float(max(vals)) if vals else 0.0


def run_g2a(cfg: dict, hnu1_protocol: dict) -> dict:
    design = hnu1_protocol["design"]
    ridge = float(design["ar_ridge"])
    shrink = float(design["corr_shrinkage"])
    rng = np.random.default_rng(int(cfg["seed"]))
    p = int(cfg["parcels"])
    T = int(cfg["T"])
    budget_tr = int(cfg["budget_tr"])
    origins = [int(o) for o in cfg["eval_origins"]]
    h_tr = int(cfg["h_tr"])
    nu_grid = [float(v) for v in cfg["nu_grid"]]
    scale_bounds = [float(v) for v in cfg["scale_bounds"]]
    marker_const = float(cfg["marker_constant"])

    session_a = rng.normal(size=(T, p))
    session_b = rng.normal(size=(T, p))
    hist = [session_a, session_b]
    scorer_params = hrs._fit_h1_student_t_causal(
        hist, budget_tr, origins, h_tr, nu_grid, scale_bounds, ridge, shrink
    )
    ref = replay_h1_calibration(
        hist, budget_tr, origins, h_tr, ridge, shrink, nu_grid, scale_bounds, return_details=True
    )
    params_match = _max_param_diff(scorer_params, ref["params"])

    leaky_ref = replay_h1_calibration(
        hist, budget_tr, origins, h_tr, ridge, shrink, nu_grid, scale_bounds, leaky_with_self=True, return_details=True
    )
    leaky_param_diff = _max_param_diff(scorer_params, leaky_ref["params"])
    leaky_record_diff = _max_record_diff(ref["records"]["corr_own"], leaky_ref["records"]["corr_own"])

    # Explicit LOO verification on the reference details
    hist_corrs = [hrs._fit_session_ar1_corr(s, ridge=ridge, shrink=shrink) for s in hist]
    loo_err = 0.0
    for h_idx in (0, 1):
        expected = np.mean([hist_corrs[j] for j in range(2) if j != h_idx], axis=0)
        for d in ref["details"]:
            if d["bkey"] == "corr_own" and d["h_idx"] == h_idx:
                loo_err = max(loo_err, float(np.max(np.abs(d["r_own_loo"] - expected))))

    # Marker session: session A constant c_j => identifiable marker correlation matrix
    marker_session = np.full((T, p), marker_const, dtype=np.float64)
    session_b2 = rng.normal(size=(T, p))
    hist_marker = [marker_session, session_b2]
    scorer_marker = hrs._fit_h1_student_t_causal(
        hist_marker, budget_tr, origins, h_tr, nu_grid, scale_bounds, ridge, shrink
    )
    ref_marker = replay_h1_calibration(
        hist_marker, budget_tr, origins, h_tr, ridge, shrink, nu_grid, scale_bounds, return_details=True
    )
    marker_param_match = _max_param_diff(scorer_marker, ref_marker["params"])
    corr_a_marker = hrs._fit_session_ar1_corr(marker_session, ridge=ridge, shrink=shrink)
    corr_b_marker = hrs._fit_session_ar1_corr(session_b2, ridge=ridge, shrink=shrink)
    h0_details = [d for d in ref_marker["details"] if d["bkey"] == "corr_own" and d["h_idx"] == 0]
    first_h0 = h0_details[0]
    marker_self_used_err = float(np.max(np.abs(first_h0["r_own_loo"] - corr_b_marker)))
    mixed_with_self = 0.5 * (corr_a_marker + corr_b_marker)
    marker_leak_norm = float(np.max(np.abs(first_h0["r_own_loo"] - mixed_with_self)))
    # q_own record must equal explicit q built from r_own_loo = corr_b (no marker contribution)
    q_expected = (
        first_h0["loc"]["s_loc"][:, None]
        * (0.5 * first_h0["loc"]["r_loc"] + 0.5 * corr_b_marker)
        * first_h0["loc"]["s_loc"][None, :]
    )
    q_match = float(np.max(np.abs(first_h0["q"] - q_expected)))
    marker_self_excluded = bool(
        marker_self_used_err <= 1e-12 and marker_leak_norm > 1e-6 and q_match <= 1e-12
    )

    static_lines = _source_search(
        hrs._fit_h1_student_t_causal,
        {
            "enumerate_hist_sessions": r"for h_idx, s_clean in enumerate\(hist_sessions_clean\)",
            "exclude_self_index": r"if j != h_idx",
            "loo_mean": r"r_own_loo = np\.mean\(\[hist_corrs\[j\] for j in range\(k_hist\) if j != h_idx\]",
            "r_adapt_own": r"r_adapt = 0\.5 \* loc\[\"r_loc\"\] \+ 0\.5 \* r_own_loo",
        },
    )
    static_ok = all(len(v) >= 1 for v in static_lines.values())

    status = "pass"
    issues: list[dict] = []
    if params_match > 1e-9:
        status = "flag"
        issues.append({"code": "replay_params_mismatch", "max_abs_diff": params_match})
    if loo_err > 1e-12:
        status = "flag"
        issues.append({"code": "loo_exclusion_error", "max_abs_diff": loo_err})
    if not marker_self_excluded or marker_param_match > 1e-9:
        status = "flag"
        issues.append(
            {
                "code": "marker_self_leakage",
                "marker_self_used_err": marker_self_used_err,
                "marker_leak_norm": marker_leak_norm,
                "q_match": q_match,
                "marker_param_match": marker_param_match,
            }
        )
    if not static_ok:
        status = "flag"
        issues.append({"code": "static_loo_pattern_missing", "lines": static_lines})
    if not (leaky_record_diff > 1e-9):
        status = "flag"
        issues.append({"code": "leaky_sensitivity_test_not_sensitive", "leaky_record_diff": leaky_record_diff})
    return {
        "status": status,
        "issues": issues,
        "params_match_max_abs_diff": params_match,
        "scorer_params": scorer_params,
        "replay_params": ref["params"],
        "loo_self_exclusion_max_abs_err": loo_err,
        "leaky_variant_summary": {
            "param_max_abs_diff_vs_scorer": leaky_param_diff,
            "record_max_abs_diff_vs_loo": leaky_record_diff,
            "sensitivity_ok": bool(leaky_record_diff > 1e-9),
        },
        "marker_summary": {
            "marker_constant": marker_const,
            "marker_corr_is_identity": bool(np.allclose(corr_a_marker, np.eye(p), atol=1e-12)),
            "r_own_h0_equals_other_session_max_abs_err": marker_self_used_err,
            "r_own_h0_difference_if_marker_mixed_in": marker_leak_norm,
            "q_own_matches_explicit_other_session_max_abs_err": q_match,
            "marker_params_match_scorer_max_abs_diff": marker_param_match,
            "marker_self_excluded": marker_self_excluded,
        },
        "static_checks": {"patterns": static_lines, "ok": static_ok},
    }


def run_g2b(cfg: dict, hnu1_protocol: dict) -> dict:
    design = hnu1_protocol["design"]
    ridge = float(design["ar_ridge"])
    shrink = float(design["corr_shrinkage"])
    rng = np.random.default_rng(int(cfg["seed"]))
    p = int(cfg["parcels"])
    T = int(cfg["T"])
    budget_tr = int(cfg["budget_tr"])
    origins = [int(o) for o in cfg["eval_origins"]]
    h_tr = int(cfg["h_tr"])
    nu_grid = [float(v) for v in cfg["nu_grid"]]
    scale_bounds = [float(v) for v in cfg["scale_bounds"]]
    prefix_end = int(cfg["prefix_end"])
    cal_origins = [int(v) for v in cfg["calibration_origins"]]

    s = rng.normal(size=(T, p))
    scorer_params = hrs._fit_h1_student_t_causal(
        [s], budget_tr, origins, h_tr, nu_grid, scale_bounds, ridge, shrink
    )
    ref = replay_h1_calibration(
        [s], budget_tr, origins, h_tr, ridge, shrink, nu_grid, scale_bounds, return_details=True
    )
    params_match = _max_param_diff(scorer_params, ref["params"])

    # Perturb rows at and beyond origin 120 + h_tr (index 124+) -> must not affect calibration at all
    s_future = s.copy()
    s_future[124:] = rng.normal(size=s_future[124:].shape) * 100.0 + 50.0
    scorer_future = hrs._fit_h1_student_t_causal(
        [s_future], budget_tr, origins, h_tr, nu_grid, scale_bounds, ridge, shrink
    )
    future_param_delta = _max_param_diff(scorer_params, scorer_future)
    ref_future = replay_h1_calibration(
        [s_future], budget_tr, origins, h_tr, ridge, shrink, nu_grid, scale_bounds
    )
    future_record_delta = _max_record_diff(ref["records"]["corr_own"], ref_future["records"]["corr_own"])

    # Perturb truth rows [120,124) -> records must change (boundary is inclusive of truth end index 123)
    s_truth = s.copy()
    s_truth[120:124] = rng.normal(size=(4, p)) * 10.0
    ref_truth = replay_h1_calibration(
        [s_truth], budget_tr, origins, h_tr, ridge, shrink, nu_grid, scale_bounds
    )
    truth_record_delta = _max_record_diff(ref["records"]["corr_own"], ref_truth["records"]["corr_own"])

    r_own_sub = hrs._fit_session_ar1_corr(s[:prefix_end], ridge=ridge, shrink=shrink)
    r_own_full = hrs._fit_session_ar1_corr(s, ridge=ridge, shrink=shrink)
    r_own_sub_prefix_delta = float(np.max(np.abs(r_own_sub - r_own_full)))
    details_rho = [d for d in ref["details"] if d["bkey"] == "corr_own"]
    r_own_prefix_err = float(max(np.max(np.abs(d["r_own_loo"] - r_own_sub)) for d in details_rho))
    effective_sub_b = min(budget_tr, 60)
    calibration_last_index = max(cal_origins) + h_tr - 1  # 120 + 4 - 1 = 123 (last used truth row)
    earliest_eval_origin = int(cfg["earliest_eval_origin"])
    strictly_before_eval = bool(calibration_last_index < earliest_eval_origin)
    # Windows used inside calibration for origin 120: [120 - sub_b, 120)
    max_window_end_exclusive = 120
    max_used_row_index = max(calibration_last_index, max_window_end_exclusive - 1)

    static_lines = _source_search(
        hrs._fit_h1_student_t_causal,
        {
            "r_own_sub_prefix": r"r_own_sub = _fit_session_ar1_corr\(s_clean\[:120\]",
            "fixed_origins": r"for o_t in \(60, 90, 120\)",
            "sub_b_clip": r"sub_b = min\(budget_tr, 60\)",
            "local_window_call": r"_fit_local_prefix_window\(s_clean, o_t, sub_b",
        },
    )
    static_ok = all(len(v) >= 1 for v in static_lines.values())

    status = "pass"
    issues: list[dict] = []
    if params_match > 1e-9:
        status = "flag"
        issues.append({"code": "k1_replay_mismatch", "max_abs_diff": params_match})
    if future_param_delta > 0.0 or future_record_delta > 0.0:
        status = "flag"
        issues.append(
            {
                "code": "k1_future_leakage_beyond_row_123",
                "param_delta": future_param_delta,
                "record_delta": future_record_delta,
            }
        )
    if not (truth_record_delta > 1e-12):
        status = "flag"
        issues.append({"code": "k1_truth_boundary_not_effective", "truth_record_delta": truth_record_delta})
    if r_own_prefix_err > 1e-12:
        status = "flag"
        issues.append({"code": "r_own_sub_prefix_mismatch", "err": r_own_prefix_err})
    if not strictly_before_eval:
        status = "flag"
        issues.append({"code": "calibration_overlaps_eval_origin", "calibration_last_index": calibration_last_index})
    if not static_ok:
        status = "flag"
        issues.append({"code": "static_k1_pattern_missing", "lines": static_lines})
    return {
        "status": status,
        "issues": issues,
        "params_match_max_abs_diff": params_match,
        "scorer_params": scorer_params,
        "replay_params": ref["params"],
        "calibration_origins": cal_origins,
        "effective_sub_budget_tr": effective_sub_b,
        "prefix_end_exclusive": prefix_end,
        "calibration_last_row_index": calibration_last_index,
        "max_used_row_index": max_used_row_index,
        "max_window_end_exclusive": max_window_end_exclusive,
        "earliest_eval_origin": earliest_eval_origin,
        "strictly_before_eval_origin": strictly_before_eval,
        "future_perturbation_beyond_row_123": {
            "param_max_abs_delta": future_param_delta,
            "record_max_abs_delta": future_record_delta,
        },
        "truth_rows_120_124_perturbation_record_delta": truth_record_delta,
        "r_own_sub_equals_prefix": bool(r_own_prefix_err <= 1e-12),
        "r_own_sub_vs_full_session_max_abs_diff": r_own_sub_prefix_delta,
        "static_checks": {"patterns": static_lines, "ok": static_ok},
    }


def run_g2c(cfg: dict, hnu1_protocol: dict) -> dict:
    design = hnu1_protocol["design"]
    ridge = float(design["ar_ridge"])
    shrink = float(design["corr_shrinkage"])
    rng = np.random.default_rng(int(cfg["seed"]))
    p = int(cfg["parcels"])
    T = int(cfg["T"])
    budget = int(cfg["budget_tr"])
    o_t = int(cfg["o_t"])
    h_tr = int(cfg["h_tr"])
    ctx_tr = int(cfg["ctx_tr"])
    probe_ctx = int(cfg["probe_ctx_tr"])
    s = rng.normal(size=(T, p))

    loc = hrs._fit_local_prefix_window(s, o_t, budget, ctx_tr=ctx_tr, h_tr=h_tr, ridge=ridge, shrink=shrink)
    start = o_t - budget
    win = s[start:o_t]
    mu = np.mean(win, axis=0)
    sd = np.maximum(np.std(win, axis=0, ddof=1), 1e-6)
    z_win = (win - mu[None, :]) / sd[None, :]
    x, y = z_win[:-1], z_win[1:]
    d = np.clip(np.sum(x * y, axis=0) / (np.sum(x * x, axis=0) + ridge), -0.98, 0.98)
    innov_w = y - x * d[None, :]
    cov_loc = np.cov(innov_w, rowvar=False, ddof=1)
    r_loc_expected, s_loc_expected = hrs._cov_to_corr_and_sd(cov_loc, shrink=shrink)
    z_last = z_win[-1]
    mean_expected = np.stack([(d ** (h_i + 1)) * z_last for h_i in range(h_tr)], axis=0)
    truth_expected = (s[o_t : o_t + h_tr] - mu[None, :]) / sd[None, :]
    err_expected = truth_expected - mean_expected
    innov_expected = err_expected.copy()
    innov_expected[1:] -= d * err_expected[:-1]

    arithmetic_diffs = {
        "window_length": abs(len(win) - budget),
        "d": float(np.max(np.abs(loc["d"] - d))),
        "r_loc": float(np.max(np.abs(loc["r_loc"] - r_loc_expected))),
        "s_loc": float(np.max(np.abs(loc["s_loc"] - s_loc_expected))),
        "mean": float(np.max(np.abs(loc["mean"] - mean_expected))),
        "truth": float(np.max(np.abs(loc["truth"] - truth_expected))),
        "err": float(np.max(np.abs(loc["err"] - err_expected))),
        "innov": float(np.max(np.abs(loc["innov"] - innov_expected))),
    }
    arithmetic_ok = bool(max(arithmetic_diffs.values()) <= 1e-12)

    def _loc_delta(row_idx: int, delta: float) -> dict:
        s2 = s.copy()
        s2[row_idx] = s2[row_idx] + delta
        l2 = hrs._fit_local_prefix_window(s2, o_t, budget, ctx_tr=ctx_tr, h_tr=h_tr, ridge=ridge, shrink=shrink)
        stats_diff = max(
            float(np.max(np.abs(l2["d"] - loc["d"]))),
            float(np.max(np.abs(l2["r_loc"] - loc["r_loc"]))),
            float(np.max(np.abs(l2["s_loc"] - loc["s_loc"]))),
        )
        mean_diff = float(np.max(np.abs(l2["mean"] - loc["mean"])))
        truth_diff = float(np.max(np.abs(l2["truth"] - loc["truth"])))
        return {"stats_diff": stats_diff, "mean_diff": mean_diff, "truth_diff": truth_diff}

    boundary = {
        "before_window": _loc_delta(start - 1, 7.0),
        "window_start": _loc_delta(start, 7.0),
        "window_last": _loc_delta(o_t - 1, 7.0),
        "truth_first": _loc_delta(o_t, 7.0),
        "truth_last": _loc_delta(o_t + h_tr - 1, 7.0),
        "after_truth": _loc_delta(o_t + h_tr, 7.0),
    }
    boundary_ok = bool(
        boundary["before_window"]["stats_diff"] == 0.0
        and boundary["before_window"]["truth_diff"] == 0.0
        and boundary["after_truth"]["stats_diff"] == 0.0
        and boundary["after_truth"]["truth_diff"] == 0.0
        and boundary["window_start"]["stats_diff"] > 1e-12
        and boundary["window_last"]["stats_diff"] > 1e-12
        and boundary["window_last"]["mean_diff"] > 1e-12
        and boundary["truth_first"]["stats_diff"] == 0.0
        and boundary["truth_first"]["truth_diff"] > 1e-12
        and boundary["truth_last"]["stats_diff"] == 0.0
        and boundary["truth_last"]["truth_diff"] > 1e-12
    )

    # Boundary exceptions: start < 0 and o_t + h_tr > T raise; exact boundaries are valid
    def _raises(ot: int, b: int) -> bool:
        try:
            hrs._fit_local_prefix_window(s, ot, b, ctx_tr=ctx_tr, h_tr=h_tr, ridge=ridge, shrink=shrink)
            return False
        except ValueError:
            return True

    invalid_start_raises = _raises(10, 20)
    invalid_end_raises = _raises(T - h_tr + 1, budget)
    exact_start_valid = not _raises(budget, budget)
    exact_end_valid = not _raises(T - h_tr, budget)
    exceptions_ok = bool(invalid_start_raises and invalid_end_raises and exact_start_valid and exact_end_valid)

    loc_probe = hrs._fit_local_prefix_window(s, o_t, budget, ctx_tr=probe_ctx, h_tr=h_tr, ridge=ridge, shrink=shrink)
    ctx_probe_diff = max(
        float(np.max(np.abs(loc_probe[k] - loc[k])))
        for k in ("d", "r_loc", "s_loc", "mean", "truth", "err", "innov")
    )
    ctx_tr_unused = bool(ctx_probe_diff == 0.0)

    static_lines = _source_search(
        hrs._fit_local_prefix_window,
        {
            "start_index": r"start = int\(o_t\) - int\(budget_tr\)",
            "window_slice": r"win = ts_clean\[start:o_t\]",
            "truth_slice": r"truth = \(ts_clean\[o_t : o_t \+ h_tr\]",
            "bounds_check": r"if start < 0 or \(o_t \+ h_tr\) > ts_clean\.shape\[0\]",
            "ctx_unused": r"_ = ctx_tr",
        },
    )
    static_ok = all(len(v) >= 1 for v in static_lines.values())

    findings: list[dict] = []
    if ctx_tr_unused:
        findings.append(
            {
                "code": "history_context_tr_unused",
                "severity": "protocol_divergence_nonleakage",
                "detail": "design.history_context_tr=27 is threaded as ctx_tr but discarded via `_ = ctx_tr`; numerical outputs invariant to ctx_tr.",
                "ctx_tr": ctx_tr,
                "probe_ctx_tr": probe_ctx,
            }
        )
    status = "pass"
    issues: list[dict] = []
    if not (arithmetic_ok and boundary_ok and exceptions_ok and static_ok):
        status = "flag"
        issues.append(
            {
                "code": "index_arithmetic_failure",
                "arithmetic_ok": arithmetic_ok,
                "boundary_ok": boundary_ok,
                "exceptions_ok": exceptions_ok,
                "static_ok": static_ok,
            }
        )
    return {
        "status": status,
        "issues": issues,
        "findings": findings,
        "start_index": start,
        "window_end_exclusive": o_t,
        "truth_start": o_t,
        "truth_end_exclusive": o_t + h_tr,
        "window_arithmetic_max_abs_diffs": arithmetic_diffs,
        "arithmetic_ok": arithmetic_ok,
        "boundary_tests": boundary,
        "boundary_tests_ok": boundary_ok,
        "exception_tests": {
            "start_negative_raises": invalid_start_raises,
            "end_overflow_raises": invalid_end_raises,
            "exact_start_zero_valid": exact_start_valid,
            "exact_end_T_valid": exact_end_valid,
            "ok": exceptions_ok,
        },
        "ctx_tr_ignored": ctx_tr_unused,
        "ctx_tr_probe_max_abs_diff": ctx_probe_diff,
        "static_checks": {"patterns": static_lines, "ok": static_ok},
    }


def run_g2d(cfg: dict, hnu1_protocol: dict) -> dict:
    design = hnu1_protocol["design"]
    seed_base = int(design["seed"])
    p = int(cfg["parcels"])
    draw_pairs = int(cfg["draw_pairs"])
    h_tr = int(cfg["h_tr"])
    s_idx = int(cfg["s_idx"])
    t_idx = int(cfg["t_idx"])
    k_hist = int(cfg["k_hist"])
    b_s = int(cfg["b_s"])
    o_t = int(cfg["o_t"])
    nu_a = float(cfg["nu_a"])
    nu_b = float(cfg["nu_b"])

    normals = np.random.default_rng([seed_base, s_idx, t_idx, o_t]).standard_normal(
        (2, draw_pairs, h_tr, p)
    )
    normals_regen = np.random.default_rng([seed_base, s_idx, t_idx, o_t]).standard_normal(
        (2, draw_pairs, h_tr, p)
    )
    normals_regen_ok = bool(np.array_equal(normals, normals_regen))

    chi_seed = [seed_base + 500, s_idx, k_hist, b_s, o_t]
    chi_a = np.clip(
        np.random.default_rng(chi_seed).chisquare(df=nu_a, size=(2, draw_pairs)) / nu_a, 1e-6, 1e6
    )
    chi_a_regen = np.clip(
        np.random.default_rng(chi_seed).chisquare(df=nu_a, size=(2, draw_pairs)) / nu_a, 1e-6, 1e6
    )
    chi_same_nu_equal = bool(np.array_equal(chi_a, chi_a_regen))
    chi_b = np.clip(
        np.random.default_rng(chi_seed).chisquare(df=nu_b, size=(2, draw_pairs)) / nu_b, 1e-6, 1e6
    )
    chi_diff_nu_differs = bool(not np.allclose(chi_a, chi_b))
    chi_seed_t0 = [seed_base + 500, s_idx, k_hist, b_s, o_t]
    chi_seed_t1 = [seed_base + 500, s_idx, k_hist, b_s, o_t]  # t_idx intentionally absent in scorer
    chi_shared_across_target_sessions = bool(chi_seed_t0 == chi_seed_t1)

    # Verify energy sensitivity to shared normals using scorer.score_path_metrics
    rng = np.random.default_rng(int(cfg["seed"]))
    truth = rng.normal(size=(h_tr, p))
    mean = np.zeros((h_tr, p), dtype=np.float64)
    d = np.zeros(p, dtype=np.float64)
    q = np.eye(p, dtype=np.float64)
    base_kw = dict(truth=truth, mean=mean, d=d, q_cov=q, scale=1.0)
    m_norm1 = hrs.score_path_metrics(nu=nu_a, normals=normals, chi_draws=chi_a, compute_energy=True, **base_kw)
    m_norm2 = hrs.score_path_metrics(nu=nu_a, normals=normals, chi_draws=chi_a, compute_energy=True, **base_kw)
    other_normals = np.random.default_rng([seed_base, s_idx, t_idx, o_t + 1]).standard_normal(
        (2, draw_pairs, h_tr, p)
    )
    m_other = hrs.score_path_metrics(nu=nu_a, normals=other_normals, chi_draws=chi_a, compute_energy=True, **base_kw)
    same_normals_same_energy = bool(abs(m_norm1["energy"] - m_norm2["energy"]) == 0.0)
    different_normals_changes_energy = bool(abs(m_norm1["energy"] - m_other["energy"]) > 1e-12)

    src = inspect.getsource(hrs._evaluate_cohort_group)
    norm = re.sub(r"\s+", " ", src)
    static_checks = {
        "single_crn_normals_precomputed": "crn_normals[(sub, ses, o_t)] = np.random.default_rng([seed_base, s_idx, t_idx, o_t])" in norm,
        "normals_lookup_shared_across_arms": "nrm = crn_normals[(sub, ses, o_t)]" in norm,
        "chi_seed_structure": "chi_rng_base = [seed_base + 500, s_idx, k_hist, b_s, o_t]" in norm,
        "chi_seed_shared_local_own_swap": norm.count("chi_rng_base") >= 2,
        "corr_swap_energy_strided": "(d_idx % 5 == 0)" in norm,
        "nu_h1_dead_variable": "nu_h1 = h1_params" in norm and "_ = nu_h1" in norm,
    }
    findings: list[dict] = []
    if chi_diff_nu_differs:
        findings.append(
            {
                "code": "chi_draws_not_coupled_when_nu_differs",
                "severity": "note",
                "detail": "H1_student_t_cv uses local vs corr_own nu in different arms; identical chi seed but different df yields different chi variates, so CRN coupling across arms is exact only for equal nu.",
            }
        )
    if static_checks["corr_swap_energy_strided"]:
        findings.append(
            {
                "code": "corr_swap_energy_strided_every_5_donors",
                "severity": "note",
                "detail": "corr_swap energy is computed only for donor indices d_idx % 5 == 0 and averaged over those donors while NLL/coverage average over all donors.",
            }
        )
    status = "pass"
    issues: list[dict] = []
    if not (
        normals_regen_ok
        and chi_same_nu_equal
        and same_normals_same_energy
        and different_normals_changes_energy
        and static_checks["single_crn_normals_precomputed"]
        and static_checks["normals_lookup_shared_across_arms"]
        and static_checks["chi_seed_structure"]
        and static_checks["chi_seed_shared_local_own_swap"]
    ):
        status = "flag"
        issues.append({"code": "crn_seed_structure_mismatch", "static_checks": static_checks})
    return {
        "status": status,
        "issues": issues,
        "findings": findings,
        "seed_base": seed_base,
        "normal_seed_structure": [seed_base, s_idx, t_idx, o_t],
        "chi_seed_structure": chi_seed,
        "normals_seed_reproducible": normals_regen_ok,
        "chi_seed_reproducible_equal_nu": chi_same_nu_equal,
        "chi_differs_when_nu_differs": chi_diff_nu_differs,
        "chi_shared_across_target_sessions": chi_shared_across_target_sessions,
        "same_normals_same_energy": same_normals_same_energy,
        "different_normals_changes_energy": different_normals_changes_energy,
        "static_checks": static_checks,
    }


def run_g2(audit_protocol: dict, hnu1_protocol: dict) -> dict:
    cfg = audit_protocol["gates"]["G2"]
    g2a = run_g2a(cfg["g2a"], hnu1_protocol)
    g2b = run_g2b(cfg["g2b"], hnu1_protocol)
    g2c = run_g2c(cfg["g2c"], hnu1_protocol)
    g2d = run_g2d(cfg["g2d"], hnu1_protocol)
    subgates = {"G2a": g2a, "G2b": g2b, "G2c": g2c, "G2d": g2d}
    flags = [k for k, v in subgates.items() if v["status"] == "flag"]
    status = "flag" if flags else "pass"
    return {
        "status": status,
        "flagged_subgates": flags,
        "subgates": subgates,
        "leakage_detected": bool(
            g2a["status"] == "flag"
            or g2b["status"] == "flag"
            or (not g2a["marker_summary"]["marker_self_excluded"])
            or (g2b["future_perturbation_beyond_row_123"]["param_max_abs_delta"] > 0.0)
        ),
    }


# ---------------------------------------------------------------------------
# G3: donor dependence replay (downsampled single cell K=4, B=120s, H1_student_t_cv)
# ---------------------------------------------------------------------------


def _spearman_perm_test(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int,
    seed: int,
) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return {
            "rho": 0.0,
            "perm_p_two_sided": 1.0,
            "perm_p_greater": 1.0,
            "perm_p_less": 1.0,
            "n": int(x.size),
            "degenerate": True,
        }
    obs = float(spearmanr(x, y).statistic)
    if not math.isfinite(obs):
        obs = 0.0
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_perm), dtype=np.float64)
    for i in range(int(n_perm)):
        yp = rng.permutation(y)
        r = spearmanr(x, yp).statistic
        stats[i] = float(r) if math.isfinite(float(r)) else 0.0
    p_two = float((1 + np.sum(np.abs(stats) >= abs(obs) - 1e-12)) / (n_perm + 1))
    p_greater = float((1 + np.sum(stats >= obs - 1e-12)) / (n_perm + 1))
    p_less = float((1 + np.sum(stats <= obs + 1e-12)) / (n_perm + 1))
    return {
        "rho": _safe_float(obs),
        "perm_p_two_sided": _safe_float(p_two, 1.0),
        "perm_p_greater": _safe_float(p_greater, 1.0),
        "perm_p_less": _safe_float(p_less, 1.0),
        "n": int(x.size),
        "degenerate": False,
        "n_perm": int(n_perm),
        "seed": int(seed),
    }


def _g3c_pair_spearman_perm(
    dists_by_receiver: dict[str, np.ndarray],
    nlls_by_receiver: dict[str, np.ndarray],
    n_perm: int,
    seed: int,
) -> dict:
    flat_d = np.concatenate([dists_by_receiver[r] for r in sorted(dists_by_receiver)])
    flat_n = np.concatenate([nlls_by_receiver[r] for r in sorted(dists_by_receiver)])
    if flat_d.size < 3 or np.std(flat_d) <= 1e-15 or np.std(flat_n) <= 1e-15:
        return {
            "rho": 0.0,
            "perm_p_one_sided_positive": 1.0,
            "perm_p_two_sided": 1.0,
            "n_pairs": int(flat_d.size),
            "degenerate": True,
        }
    obs = float(spearmanr(flat_d, flat_n).statistic)
    if not math.isfinite(obs):
        obs = 0.0
    receivers = sorted(dists_by_receiver)
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_perm), dtype=np.float64)
    for pi in range(int(n_perm)):
        parts = []
        for r in receivers:
            arr = nlls_by_receiver[r]
            parts.append(arr[rng.permutation(arr.size)])
        y_perm = np.concatenate(parts)
        val = spearmanr(flat_d, y_perm).statistic
        stats[pi] = float(val) if math.isfinite(float(val)) else 0.0
    p_pos = float((1 + np.sum(stats >= obs - 1e-12)) / (n_perm + 1))
    p_two = float((1 + np.sum(np.abs(stats) >= abs(obs) - 1e-12)) / (n_perm + 1))
    return {
        "rho": _safe_float(obs),
        "perm_p_one_sided_positive": _safe_float(p_pos, 1.0),
        "perm_p_two_sided": _safe_float(p_two, 1.0),
        "n_pairs": int(flat_d.size),
        "degenerate": False,
        "n_perm": int(n_perm),
        "seed": int(seed),
    }


def replay_g3_corr_swap_single_cell(
    sub_cache: dict[str, dict],
    meta_by_sub: dict[str, dict],
    subjects: list[str],
    hnu1_protocol: dict,
    cfg: dict,
) -> dict:
    """Replay corr_swap per-donor joint_nll for the pre-registered single cell."""
    design = hnu1_protocol["design"]
    cohort = hnu1_protocol["cohort"]
    k_hist = int(cfg["k_hist"])
    b_s = int(cfg["budget_s"])
    use_hist = list(cohort["k_history_slices"][str(k_hist)])
    target_ses = list(cohort["target_sessions"])
    hist_all = list(cohort["history_sessions_ordered"])
    b_tr = int(design["budget_tr_map"][str(b_s)])
    origins = [int(o) for o in design["shared_eval_origins"]]
    h_tr = int(design["horizon_tr"])
    ridge = float(design["ar_ridge"])
    shrink = float(design["corr_shrinkage"])
    nu_grid = [float(v) for v in hnu1_protocol["h1_cv_bounds"]["nu_grid"]]
    scale_bounds = [float(v) for v in hnu1_protocol["h1_cv_bounds"]["scale_bounds"]]
    family = str(cfg.get("family", "H1_student_t_cv"))

    sess_corr = {
        sub: {ses: hrs._fit_session_ar1_corr(sub_cache[sub]["ts"][ses], ridge=ridge, shrink=shrink) for ses in hist_all}
        for sub in subjects
    }
    r_hist_k = {
        sub: np.mean([sess_corr[sub][ses] for ses in use_hist], axis=0) for sub in subjects
    }
    # Pairwise Frobenius distances between receiver and donor historical corr matrices
    frob_dist: dict[tuple[str, str], float] = {}
    for r in subjects:
        for d in subjects:
            if r != d:
                frob_dist[(r, d)] = float(np.linalg.norm(r_hist_k[r] - r_hist_k[d], ord="fro"))

    pair_nll: dict[tuple[str, str], float] = {}
    donor_pool: dict[str, list[str]] = {r: [d for d in subjects if d != r] for r in subjects}
    p_len = int(sub_cache[subjects[0]]["ts"][hist_all[0]].shape[1])
    dummy_normals = np.zeros((2, 1, h_tr, p_len), dtype=np.float64)
    for sub in subjects:
        donors = donor_pool[sub]
        r_donors_k = [r_hist_k[d] for d in donors]
        hist_ts_list = [sub_cache[sub]["ts"][s] for s in use_hist]
        h1_params = hrs._fit_h1_student_t_causal(
            hist_ts_list, b_tr, origins, h_tr, nu_grid, scale_bounds, ridge, shrink
        )
        donor_accum: dict[str, list[float]] = {d: [] for d in donors}
        for ses in target_ses:
            ts_c = sub_cache[sub]["ts"][ses]
            for o_t in origins:
                loc = hrs._fit_local_prefix_window(
                    ts_c, o_t, b_tr, h_tr=h_tr, ridge=ridge, shrink=shrink
                )
                s_loc, r_loc = loc["s_loc"], loc["r_loc"]
                for d, r_d in zip(donors, r_donors_k):
                    q_sw = (s_loc[:, None] * (0.5 * r_loc + 0.5 * r_d)) * s_loc[None, :]
                    q_use, nu_u, sc_u = hrs._transform_q_for_family(
                        family, "corr_swap", q_sw, hnu1_protocol, h1_params
                    )
                    metrics = hrs.score_path_metrics(
                        loc["truth"],
                        loc["mean"],
                        loc["d"],
                        q_use,
                        nu_u,
                        sc_u,
                        dummy_normals,
                        None,
                        compute_energy=False,
                    )
                    donor_accum[d].append(float(metrics["joint_nll"]))
        for d in donors:
            pair_nll[(sub, d)] = float(np.mean(donor_accum[d]))

    return {
        "pair_nll": pair_nll,
        "frob_dist": frob_dist,
        "donor_pool": donor_pool,
        "r_hist_k": r_hist_k,
        "use_hist": use_hist,
        "target_ses": target_ses,
        "origins": origins,
        "b_tr": b_tr,
    }


def analyze_g3_from_pair_nll(
    subjects: list[str],
    pair_nll: dict[tuple[str, str], float],
    frob_dist: dict[tuple[str, str], float],
    meta_by_sub: dict[str, dict],
    use_hist: list[str],
    cfg: dict,
) -> dict:
    n = len(subjects)
    donors = list(subjects)
    pair = {r: {d: pair_nll[(r, d)] for d in subjects if d != r} for r in subjects}
    # Global corr_swap joint NLL = equal-weight mean over receivers of mean over LOO donors
    recv_means = {r: float(np.mean(list(pair[r].values()))) for r in subjects}
    global_mean = float(np.mean(list(recv_means.values())))

    # Leave-one-donor-out perturbation of the global mean joint NLL
    loo_effects: dict[str, float] = {}
    donor_mean_score: dict[str, float] = {}
    for d in donors:
        loo_receiver_means = []
        for r in subjects:
            pool = [d2 for d2 in pair[r] if d2 != d]
            if pool:
                loo_receiver_means.append(float(np.mean([pair[r][d2] for d2 in pool])))
            else:
                loo_receiver_means.append(pair[r][d])  # only receiver==d with pool unaffected impossible in n>=2
        loo_global = float(np.mean(loo_receiver_means))
        loo_effects[d] = float(loo_global - global_mean)
        donor_mean_score[d] = float(np.mean([pair[r][d] for r in subjects if r != d]))
    abs_sum = float(sum(abs(v) for v in loo_effects.values()))
    shares = {
        d: (abs(loo_effects[d]) / abs_sum if abs_sum > 1e-18 else 0.0) for d in donors
    }
    effects_vec = np.array([loo_effects[d] for d in donors], dtype=np.float64)
    if effects_vec.size > 2 and float(np.std(effects_vec)) > 1e-15:
        skew_effects = float(skew(effects_vec, bias=False))
        if not math.isfinite(skew_effects):
            skew_effects = 0.0
    else:
        skew_effects = 0.0
    max_donor = max(donors, key=lambda d: shares[d]) if donors else None
    max_share = float(shares[max_donor]) if max_donor is not None else 0.0
    g3a_flagged = bool(max_share > float(cfg["g3a_max_influence_share"]))

    # G3b: donor QC history-session means vs signed donor advantage / influence magnitude
    qc_metrics = ("fd_mean", "tsnr_mriqc", "causal_tsnr_median")
    qc_by_metric: dict[str, dict[str, float]] = {m: {} for m in qc_metrics}
    for d in donors:
        sm = meta_by_sub[d]["sessions"]
        for m in qc_metrics:
            qc_by_metric[m][d] = float(np.mean([float(sm[s][m]) for s in use_hist]))
    # loo_effect = LOO_global - global_mean: positive means removing donor raises NLL => donor lowers NLL (better)
    donor_advantage = {d: loo_effects[d] for d in donors}
    abs_effect = {d: abs(loo_effects[d]) for d in donors}
    perm_seed = int(cfg["perm_seed"])
    n_perm = int(cfg["n_perm"])
    g3b_results: dict[str, dict] = {}
    g3b_flag_reasons: list[str] = []
    for idx, m in enumerate(qc_metrics):
        qc_vec = np.array([qc_by_metric[m][d] for d in donors], dtype=np.float64)
        adv_vec = np.array([donor_advantage[d] for d in donors], dtype=np.float64)
        mag_vec = np.array([abs_effect[d] for d in donors], dtype=np.float64)
        signed = _spearman_perm_test(qc_vec, adv_vec, n_perm=n_perm, seed=perm_seed + idx * 2)
        magnitude = _spearman_perm_test(qc_vec, mag_vec, n_perm=n_perm, seed=perm_seed + idx * 2 + 1)
        g3b_results[m] = {
            "qc_history_mean": {d: qc_by_metric[m][d] for d in donors},
            "spearman_vs_donor_advantage": signed,
            "spearman_vs_abs_loo_effect": magnitude,
        }
        for label, stat in (("signed", signed), ("magnitude", magnitude)):
            if (
                (not stat["degenerate"])
                and abs(stat["rho"]) > float(cfg["g3b_abs_rho_min"])
                and stat["perm_p_two_sided"] < float(cfg["g3b_perm_p_max"])
            ):
                reason = f"{m}_{label}_rho={stat['rho']:.4f}_p={stat['perm_p_two_sided']:.4f}"
                g3b_flag_reasons.append(reason)
    g3b_flagged = bool(len(g3b_flag_reasons) > 0)

    # G3c: donor-receiver Frobenius distance vs donor joint_nll contribution
    dists_by_r: dict[str, np.ndarray] = {}
    nlls_by_r: dict[str, np.ndarray] = {}
    for r in subjects:
        ds = [d for d in subjects if d != r]
        dists_by_r[r] = np.array([frob_dist[(r, d)] for d in ds], dtype=np.float64)
        nlls_by_r[r] = np.array([pair[r][d] for d in ds], dtype=np.float64)
    g3c = _g3c_pair_spearman_perm(
        dists_by_r, nlls_by_r, n_perm=int(cfg["n_perm"]), seed=int(cfg["perm_seed"]) + 100
    )
    g3c_flagged = bool(
        (not g3c["degenerate"])
        and g3c["rho"] > float(cfg["g3c_rho_min"])
        and g3c["perm_p_one_sided_positive"] < float(cfg["g3c_perm_p_max"])
    )

    flagged_reasons: list[str] = []
    if g3a_flagged:
        flagged_reasons.append(f"G3a_donor_sensitive:max_share={max_share:.4f}_donor={max_donor}")
    if g3b_flagged:
        flagged_reasons.extend([f"G3b_quality_driven:{r}" for r in g3b_flag_reasons])
    if g3c_flagged:
        flagged_reasons.append(
            f"G3c_matching_attribution:rho={g3c['rho']:.4f}_p={g3c['perm_p_one_sided_positive']:.4f}"
        )
    return {
        "status": "flag" if flagged_reasons else "pass",
        "flagged_reasons": flagged_reasons,
        "n_subjects": n,
        "corr_swap_joint_nll_mean": _safe_float(global_mean),
        "receiver_mean_nll": {r: _safe_float(recv_means[r]) for r in subjects},
        "g3a": {
            "status": "flag" if g3a_flagged else "pass",
            "donors": donors,
            "donor_mean_nll": {d: _safe_float(donor_mean_score[d]) for d in donors},
            "loo_effect_on_mean_nll": {d: _safe_float(loo_effects[d]) for d in donors},
            "donor_advantage": {d: _safe_float(donor_advantage[d]) for d in donors},
            "influence_share_abs": {d: _safe_float(shares[d]) for d in donors},
            "max_influence_share": _safe_float(max_share),
            "max_influence_donor": max_donor,
            "effect_distribution_skewness": _safe_float(skew_effects),
            "threshold_max_share": float(cfg["g3a_max_influence_share"]),
        },
        "g3b": {
            "status": "flag" if g3b_flagged else "pass",
            "qc_history_sessions": list(use_hist),
            "metrics": g3b_results,
            "flag_reasons": g3b_flag_reasons,
            "thresholds": {
                "abs_rho_min": float(cfg["g3b_abs_rho_min"]),
                "perm_p_max": float(cfg["g3b_perm_p_max"]),
            },
        },
        "g3c": {
            "status": "flag" if g3c_flagged else "pass",
            "frobenius_distance_vs_joint_nll": g3c,
            "thresholds": {
                "rho_min": float(cfg["g3c_rho_min"]),
                "perm_p_max": float(cfg["g3c_perm_p_max"]),
            },
            "definition": "pair-level Spearman(Fro ||R_receiver - R_donor||, joint_nll(receiver, donor)); positive rho => closer donor gives lower NLL; within-receiver label permutation p.",
        },
    }


def run_g3(cache_dir: Path, audit_protocol: dict, hnu1_protocol: dict) -> dict:
    cfg = audit_protocol["gates"]["G3"]
    cohort = hnu1_protocol["cohort"]
    subjects_all = list(cohort["unseen_primary_subjects"])
    sessions = list(cohort["history_sessions_ordered"]) + list(cohort["target_sessions"])
    comp = completed_subjects(cache_dir, subjects_all, sessions)
    pool = list(comp["complete"])
    # Keep only subjects satisfying scorer coverage >=95 (scorer hard gate)
    eligible: list[str] = []
    excluded: list[dict] = []
    metas_cache: dict[str, dict] = {}
    for sub in pool:
        try:
            meta = read_meta(cache_dir, sub)
            low = [
                s for s in sessions if int(meta["sessions"][s]["covered_parcels_ge5vox"]) < 95
            ]
            if low:
                excluded.append({"subject": sub, "code": "low_coverage_for_scorer", "sessions": low})
            else:
                metas_cache[sub] = meta
                eligible.append(sub)
        except Exception as exc:
            excluded.append({"subject": sub, "code": "meta_read_failed", "detail": str(exc)})
    min_subjects = int(cfg.get("min_subjects", 4))
    if len(eligible) < min_subjects:
        return {
            "status": "undetermined",
            "reason": "insufficient_completed_subjects",
            "n_completed_cache_subjects": len(pool),
            "n_eligible_subjects": len(eligible),
            "n_expected_subjects": len(subjects_all),
            "min_subjects_required": min_subjects,
            "missing_subjects": comp["missing"],
            "corrupt_subjects": comp["corrupt"],
            "excluded_subjects": excluded,
            "config": {
                "family": cfg.get("family"),
                "k_hist": cfg.get("k_hist"),
                "budget_s": cfg.get("budget_s"),
                "min_subjects": min_subjects,
            },
        }
    try:
        sub_cache = hrs._load_subject_cache(cache_dir, eligible, sessions)
    except Exception as exc:
        return {
            "status": "undetermined",
            "reason": "scorer_cache_load_failed",
            "detail": str(exc),
            "n_eligible_subjects": len(eligible),
            "missing_subjects": comp["missing"],
            "corrupt_subjects": comp["corrupt"],
        }
    replay = replay_g3_corr_swap_single_cell(sub_cache, metas_cache, eligible, hnu1_protocol, cfg)
    analysis = analyze_g3_from_pair_nll(
        eligible,
        replay["pair_nll"],
        replay["frob_dist"],
        metas_cache,
        replay["use_hist"],
        cfg,
    )
    analysis["config"] = {
        "family": cfg.get("family"),
        "base_cov": cfg.get("base_cov"),
        "k_hist": int(cfg["k_hist"]),
        "budget_s": int(cfg["budget_s"]),
        "budget_tr": replay["b_tr"],
        "use_history_sessions": replay["use_hist"],
        "target_sessions": replay["target_ses"],
        "eval_origins": replay["origins"],
        "n_perm": int(cfg["n_perm"]),
        "perm_seed": int(cfg["perm_seed"]),
        "budget_note": cfg.get("budget_note"),
        "subjects": cfg.get("subjects"),
    }
    analysis["n_completed_cache_subjects"] = len(pool)
    analysis["n_expected_subjects"] = len(subjects_all)
    analysis["missing_subjects"] = comp["missing"]
    analysis["corrupt_subjects"] = comp["corrupt"]
    analysis["excluded_subjects"] = excluded
    return analysis


# ---------------------------------------------------------------------------
# G4: extraction fidelity
# ---------------------------------------------------------------------------


def audit_g4a(
    cache_dir: Path,
    manifest: dict,
    subjects: list[str],
    expected_sessions: list[str],
) -> dict:
    issues: list[dict] = []
    missing_subjects: list[str] = []
    present_subjects: list[str] = []
    npz_sha_ok = 0
    bytes_ok = 0
    atlas_ok = 0
    manifest_ok = 0
    manifest_sessions = manifest.get("expected_sessions", [])
    if list(manifest_sessions) != list(expected_sessions):
        issues.append(
            {
                "subject": None,
                "session": None,
                "code": "manifest_expected_sessions_mismatch",
                "detail": {"manifest": manifest_sessions, "expected": expected_sessions},
            }
        )
    manifest_subjects = manifest.get("subjects", {})
    for sub in subjects:
        npz_p = Path(cache_dir) / f"{sub}.npz"
        meta_p = Path(cache_dir) / f"{sub}_meta.json"
        if not npz_p.exists() or not meta_p.exists():
            missing_subjects.append(sub)
            continue
        present_subjects.append(sub)
        try:
            meta = read_meta(cache_dir, sub)
        except Exception as exc:
            issues.append({"subject": sub, "session": None, "code": "meta_unreadable", "detail": str(exc)})
            continue
        if meta.get("subject") != sub:
            issues.append(
                {
                    "subject": sub,
                    "session": None,
                    "code": "meta_subject_mismatch",
                    "detail": {"meta_subject": meta.get("subject")},
                }
            )
        if not bool(meta.get("complete")):
            issues.append({"subject": sub, "session": None, "code": "meta_not_complete"})
        if meta.get("is_dev") != manifest_subjects.get(sub, {}).get("is_dev"):
            issues.append(
                {
                    "subject": sub,
                    "session": None,
                    "code": "is_dev_mismatch",
                    "detail": {"meta": meta.get("is_dev"), "manifest": manifest_subjects.get(sub, {}).get("is_dev")},
                }
            )
        ses_meta = meta.get("sessions", {})
        if set(ses_meta.keys()) != set(expected_sessions):
            issues.append(
                {
                    "subject": sub,
                    "session": None,
                    "code": "session_keys_mismatch",
                    "detail": {"missing": sorted(set(expected_sessions) - set(ses_meta)), "extra": sorted(set(ses_meta) - set(expected_sessions))},
                }
            )
            continue
        # Validate each session metadata completeness and finiteness
        for ses in expected_sessions:
            sm = ses_meta.get(ses, {})
            missing_fields = [k for k in REQUIRED_SESSION_META if k not in sm]
            if missing_fields:
                issues.append(
                    {
                        "subject": sub,
                        "session": ses,
                        "code": "session_meta_missing_fields",
                        "detail": missing_fields,
                    }
                )
            for fld in ("epi0_dice_before", "epi0_dice_after", "fd_mean", "tsnr_mriqc", "causal_tsnr_median"):
                if fld in sm and not math.isfinite(_safe_float(sm[fld], float("nan")) if isinstance(sm[fld], (int, float)) else float("nan")):
                    issues.append({"subject": sub, "session": ses, "code": "nonfinite_meta", "detail": fld})
            if "covered_parcels_ge5vox" in sm:
                cov = sm["covered_parcels_ge5vox"]
                if not isinstance(cov, int) or cov < 0 or cov > 100:
                    issues.append({"subject": sub, "session": ses, "code": "invalid_coverage", "detail": cov})
            if "dummy_trs" in sm:
                dtr = sm["dummy_trs"]
                if not isinstance(dtr, int) or dtr < 0:
                    issues.append({"subject": sub, "session": ses, "code": "invalid_dummy_trs", "detail": dtr})
        # Manifest alignment
        m_sub = manifest_subjects.get(sub)
        if m_sub is None:
            issues.append({"subject": sub, "session": None, "code": "subject_missing_from_manifest"})
        else:
            expected_bytes = None
            try:
                expected_bytes = (
                    int(m_sub["xfm_h5"]["size"])
                    + int(m_sub["t1_mask"]["size"])
                    + sum(int(m_sub["sessions"][s]["bold_size"]) + int(m_sub["sessions"][s]["mriqc_size"]) for s in expected_sessions)
                )
            except Exception:
                expected_bytes = None
            manifest_total = m_sub.get("total_stream_bytes")
            if expected_bytes is not None and manifest_total is not None and int(manifest_total) != expected_bytes:
                issues.append(
                    {
                        "subject": sub,
                        "session": None,
                        "code": "manifest_total_bytes_inconsistent",
                        "detail": {"manifest_total": manifest_total, "computed": expected_bytes},
                    }
                )
            meta_bytes = meta.get("total_streamed_bytes")
            if (
                expected_bytes is not None
                and manifest_total is not None
                and int(manifest_total) == expected_bytes
                and meta_bytes is not None
                and int(meta_bytes) == expected_bytes
            ):
                bytes_ok += 1
            else:
                issues.append(
                    {
                        "subject": sub,
                        "session": None,
                        "code": "streamed_bytes_mismatch",
                        "detail": {
                            "meta_total_streamed_bytes": meta_bytes,
                            "manifest_total_stream_bytes": manifest_total,
                            "computed_expected": expected_bytes,
                        },
                    }
                )
            if list(m_sub.get("sessions", {}).keys()) and set(m_sub.get("sessions", {}).keys()) != set(expected_sessions):
                issues.append(
                    {
                        "subject": sub,
                        "session": None,
                        "code": "manifest_session_keys_mismatch",
                        "detail": sorted(m_sub.get("sessions", {}).keys()),
                    }
                )
            else:
                manifest_ok += 1
        atlas = meta.get("atlas_receipt") or {}
        if isinstance(atlas, dict) and atlas.get("sha256") and int(atlas.get("bytes", 0)) > 0 and atlas.get("url"):
            atlas_ok += 1
        else:
            issues.append({"subject": sub, "session": None, "code": "atlas_receipt_missing_or_invalid", "detail": atlas})
        # npz checksum and array shape/finiteness
        try:
            actual_sha = _file_sha256(npz_p)
            if actual_sha != meta.get("npz_sha256"):
                issues.append(
                    {
                        "subject": sub,
                        "session": None,
                        "code": "npz_sha256_mismatch",
                        "detail": {"actual": actual_sha, "meta": meta.get("npz_sha256")},
                    }
                )
            else:
                npz_sha_ok += 1
            with np.load(npz_p) as zf:
                keys = set(zf.files)
                if not set(expected_sessions).issubset(keys):
                    issues.append(
                        {
                            "subject": sub,
                            "session": None,
                            "code": "npz_sessions_missing",
                            "detail": sorted(set(expected_sessions) - keys),
                        }
                    )
                for ses in expected_sessions:
                    if ses not in keys:
                        continue
                    arr = np.asarray(zf[ses])
                    sm = ses_meta.get(ses, {})
                    shape_meta = sm.get("shape", [])
                    raw_t = int(shape_meta[3]) if isinstance(shape_meta, list) and len(shape_meta) >= 4 else None
                    if arr.ndim != 2 or arr.shape[1] != 100 or (raw_t is not None and arr.shape[0] != raw_t):
                        issues.append(
                            {
                                "subject": sub,
                                "session": ses,
                                "code": "npz_shape_mismatch",
                                "detail": {"npz_shape": list(arr.shape), "meta_shape": shape_meta},
                            }
                        )
                    if not bool(np.all(np.isfinite(arr))):
                        issues.append(
                            {"subject": sub, "session": ses, "code": "npz_nonfinite_values"}
                        )
        except Exception as exc:
            issues.append({"subject": sub, "session": None, "code": "npz_read_failed", "detail": str(exc)})

    if issues:
        status = "flag"
    elif missing_subjects:
        status = "undetermined"
    else:
        status = "pass"
    stream_receipts_present = False
    for sub in present_subjects:
        try:
            if "stream_receipts" in read_meta(cache_dir, sub):
                stream_receipts_present = True
                break
        except Exception:
            continue
    limitations: list[dict] = []
    if not stream_receipts_present:
        limitations.append(
            {
                "code": "stream_file_sha256_receipts_not_persisted",
                "detail": "Extractor computes per-file download receipts but meta stores only npz_sha256, atlas_receipt, and total_streamed_bytes; per-session stream SHA-256 receipts are unavailable for independent audit.",
            }
        )
    return {
        "status": status,
        "n_expected_subjects": len(subjects),
        "n_present_subjects": len(present_subjects),
        "n_missing_subjects": len(missing_subjects),
        "missing_subjects": missing_subjects,
        "n_issues": len(issues),
        "issues": issues,
        "npz_sha256_verified_subjects": npz_sha_ok,
        "stream_bytes_verified_subjects": bytes_ok,
        "manifest_alignment_verified_subjects": manifest_ok,
        "atlas_receipt_verified_subjects": atlas_ok,
        "stream_file_sha_receipts_available": bool(stream_receipts_present),
        "limitations": limitations,
    }


def _dist_summary(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "min": 0.0, "p05": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": _safe_float(np.min(arr)),
        "p05": _safe_float(np.quantile(arr, 0.05)),
        "median": _safe_float(np.median(arr)),
        "p95": _safe_float(np.quantile(arr, 0.95)),
        "max": _safe_float(np.max(arr)),
        "mean": _safe_float(np.mean(arr)),
        "std": _safe_float(np.std(arr)),
    }


def audit_g4b(metas_by_sub: dict[str, dict], subjects: list[str], sessions: list[str], cfg: dict) -> dict:
    min_cov = int(cfg["min_covered_parcels_ge5vox"])
    min_dice_after = float(cfg["min_epi0_dice_after"])
    max_drop = float(cfg["max_subject_median_dice_drop"])
    require_ge_before = bool(cfg.get("require_dice_after_ge_before", True))

    records: list[dict] = []
    per_subject_medians: dict[str, float] = {}
    for sub in subjects:
        meta = metas_by_sub.get(sub)
        if meta is None:
            continue
        ses_meta = meta.get("sessions", {})
        dice_after_vals = []
        for ses in sessions:
            sm = ses_meta.get(ses)
            if not isinstance(sm, dict):
                continue
            try:
                rec = {
                    "subject": sub,
                    "session": ses,
                    "epi0_dice_before": float(sm["epi0_dice_before"]),
                    "epi0_dice_after": float(sm["epi0_dice_after"]),
                    "covered_parcels_ge5vox": int(sm["covered_parcels_ge5vox"]),
                    "dummy_trs": int(sm["dummy_trs"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            records.append(rec)
            dice_after_vals.append(rec["epi0_dice_after"])
        if dice_after_vals:
            per_subject_medians[sub] = float(np.median(dice_after_vals))

    dice_before = [r["epi0_dice_before"] for r in records]
    dice_after = [r["epi0_dice_after"] for r in records]
    dice_delta = [r["epi0_dice_after"] - r["epi0_dice_before"] for r in records]
    coverage = [float(r["covered_parcels_ge5vox"]) for r in records]
    dummy = [float(r["dummy_trs"]) for r in records]

    flagged: list[dict] = []
    for r in records:
        reasons = []
        if r["covered_parcels_ge5vox"] < min_cov:
            reasons.append("covered_parcels_below_threshold")
        if r["epi0_dice_after"] < min_dice_after:
            reasons.append("epi0_dice_after_below_threshold")
        if require_ge_before and r["epi0_dice_after"] + 1e-9 < r["epi0_dice_before"]:
            reasons.append("epi0_dice_after_lt_before")
        med = per_subject_medians.get(r["subject"])
        if med is not None and r["epi0_dice_after"] < med - max_drop:
            reasons.append("epi0_dice_after_drop_vs_subject_median")
        if reasons:
            flagged.append({**r, "reasons": reasons})
    if not records:
        status = "undetermined"
    elif flagged:
        status = "flag"
    else:
        status = "pass"
    return {
        "status": status,
        "n_sessions_checked": len(records),
        "n_flagged_sessions": len(flagged),
        "flagged_sessions": flagged,
        "distributions": {
            "epi0_dice_before": _dist_summary(dice_before),
            "epi0_dice_after": _dist_summary(dice_after),
            "epi0_dice_delta_after_minus_before": _dist_summary(dice_delta),
            "covered_parcels_ge5vox": _dist_summary(coverage),
            "dummy_trs": _dist_summary(dummy),
        },
        "subject_median_epi0_dice_after": {k: _safe_float(v) for k, v in sorted(per_subject_medians.items())},
        "thresholds": {
            "min_covered_parcels_ge5vox": min_cov,
            "min_epi0_dice_after": min_dice_after,
            "max_subject_median_dice_drop": max_drop,
            "require_dice_after_ge_before": require_ge_before,
        },
    }


def verify_dummy_trs_slicing() -> dict:
    """Behavioral check that scorer _load_subject_cache strips exactly dummy_trs leading frames."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sub = "sub-synthetic"
        ses = "ses-1"
        rng = np.random.default_rng(123456)
        raw = rng.normal(size=(12, 3)).astype(np.float32)
        dtr = 2
        npz_p = tmp_dir / f"{sub}.npz"
        np.savez_compressed(npz_p, **{ses: raw})
        meta = {
            "subject": sub,
            "complete": True,
            "npz_sha256": _file_sha256(npz_p),
            "sessions": {
                ses: {
                    "covered_parcels_ge5vox": 100,
                    "dummy_trs": dtr,
                    "fd_mean": 0.1,
                    "causal_tsnr_median": 50.0,
                }
            },
        }
        (tmp_dir / f"{sub}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        loaded = hrs._load_subject_cache(tmp_dir, [sub], [ses])
        got = loaded[sub]["ts"][ses]
        expected = raw[dtr:].astype(np.float64)
        return {
            "dummy_trs": dtr,
            "raw_shape": list(raw.shape),
            "loaded_shape": list(got.shape),
            "exact_match": bool(np.array_equal(got, expected)),
            "max_abs_diff": float(np.max(np.abs(got - expected))),
        }


def audit_g4c(
    hnu1_protocol: dict,
    metas_by_sub: dict[str, dict],
    subjects: list[str],
    sessions: list[str],
    cfg: dict,
) -> dict:
    from . import hnu1_r_extract as hre
    from . import hnu1_admission_probe as h1a

    design = hnu1_protocol["design"]
    origins = [int(o) for o in design["shared_eval_origins"]]
    h_tr = int(design["horizon_tr"])
    required_clean_trs = max(origins) + h_tr
    min_clean_trs = max(int(cfg.get("min_clean_trs", 279)), required_clean_trs)

    # Static source checks
    load_src = inspect.getsource(hrs._load_subject_cache)
    extract_fn = getattr(hre, "extract_all_subjects")
    extract_src = inspect.getsource(extract_fn)
    qc_src = inspect.getsource(h1a.causal_qc_metrics)
    static_checks = {
        "scorer_slices_dummy_trs": "ts_raw[dtr:]" in load_src,
        "scorer_reads_dummy_trs_from_meta": 'dtr = int(sm["dummy_trs"])' in load_src,
        "extractor_reads_mriqc_dummy_trs": 'int(mriqc["dummy_trs"])' in extract_src,
        "extractor_stores_full_ts": "np.savez_compressed(tmp_npz, **ts_dict)" in extract_src,
        "extractor_calls_causal_qc_without_dtr": "causal_qc_metrics(bold_4d, ts_ses)" in extract_src,
        "causal_qc_post_t0_only": "v_brain[:, 1:]" in qc_src and "ts[1:]" in qc_src,
        "causal_qc_accepts_no_dummy_trs": "dummy" not in qc_src,
        "causal_tsnr_label_post_t0": '"causal_tsnr_median_post_t0"' in qc_src,
        "extractor_stores_causal_tsnr_field": '"causal_tsnr_median": float(qc_causal["causal_tsnr_median_post_t0"])' in extract_src,
        "scorer_min_coverage_gate_95": 'if int(sm["covered_parcels_ge5vox"]) < 95:' in load_src,
    }
    slicing_check = verify_dummy_trs_slicing()

    # Per-session dummy_trs validity and clean length check
    issues: list[dict] = []
    dummy_vals: list[int] = []
    clean_lengths: list[int] = []
    for sub in subjects:
        meta = metas_by_sub.get(sub)
        if meta is None:
            continue
        ses_meta = meta.get("sessions", {})
        for ses in sessions:
            sm = ses_meta.get(ses)
            if not isinstance(sm, dict):
                continue
            dtr = sm.get("dummy_trs")
            shape = sm.get("shape", [])
            raw_t = int(shape[3]) if isinstance(shape, list) and len(shape) >= 4 else None
            if not isinstance(dtr, int) or dtr < 0:
                issues.append({"subject": sub, "session": ses, "code": "invalid_dummy_trs", "detail": dtr})
                continue
            dummy_vals.append(dtr)
            if raw_t is not None:
                clean_t = raw_t - dtr
                clean_lengths.append(clean_t)
                if clean_t < min_clean_trs:
                    issues.append(
                        {
                            "subject": sub,
                            "session": ses,
                            "code": "clean_series_too_short",
                            "detail": {"clean_t": clean_t, "required": min_clean_trs},
                        }
                    )
    max_dummy = max(dummy_vals) if dummy_vals else 0
    causal_tsnr_removes_dummy = False  # implementation excludes only frame 0, never dummy_trs
    if max_dummy > 1 and not causal_tsnr_removes_dummy:
        issues.append(
            {
                "subject": None,
                "session": None,
                "code": "causal_tsnr_caliber_includes_dummy_trs",
                "detail": {
                    "max_dummy_trs_observed": max_dummy,
                    "causal_qc_excludes": "frame 0 only (post_t0)",
                    "scoring_series_excludes": "dummy_trs leading frames via ts_raw[dtr:]",
                    "impact": "causal_tsnr_median QC metric (used by G1a/G3b) is not computed on the same dummy-TR-clean series used by the scorer.",
                },
            }
        )
    structural_ok = bool(
        all(
            static_checks[k]
            for k in (
                "scorer_slices_dummy_trs",
                "scorer_reads_dummy_trs_from_meta",
                "extractor_reads_mriqc_dummy_trs",
                "extractor_stores_full_ts",
                "extractor_calls_causal_qc_without_dtr",
                "causal_qc_post_t0_only",
                "causal_qc_accepts_no_dummy_trs",
                "causal_tsnr_label_post_t0",
                "extractor_stores_causal_tsnr_field",
                "scorer_min_coverage_gate_95",
            )
        )
        and slicing_check["exact_match"]
        and len(issues) == 0
    )
    status = "pass" if structural_ok else "flag"
    findings: list[dict] = []
    if max_dummy > 1:
        findings.append(
            {
                "code": "causal_tsnr_includes_dummy_trs",
                "severity": "warning",
                "detail": "causal_qc_metrics computes tSNR on v_brain[:, 1:] (drops t0 only) while scorer analysis uses ts_raw[dummy_trs:]; with dummy_trs>1 the QC series retains dummy frames 1..dtr-1.",
            }
        )
    return {
        "status": status,
        "issues": issues,
        "findings": findings,
        "static_checks": static_checks,
        "dummy_trs_slicing_behavior": slicing_check,
        "required_max_eval_end_row": max(origins) + h_tr,
        "min_clean_trs_required": min_clean_trs,
        "max_dummy_trs_observed": max_dummy,
        "min_clean_series_length_observed": min(clean_lengths) if clean_lengths else None,
        "causal_tsnr_excludes_dummy_trs": causal_tsnr_removes_dummy,
        "source_line_numbers": {
            "scorer_load_subject_cache": _source_search(
                hrs._load_subject_cache,
                {"dummy_slice": r"ts_raw\[dtr:\]", "dummy_read": r'dtr = int\(sm\["dummy_trs"\]\)'},
            ),
            "hnu1_admission_probe_causal_qc_metrics": _source_search(
                h1a.causal_qc_metrics,
                {"post_t0_slice": r"v_brain\[:, 1:\]", "parcel_diff_post_t0": r"diffs = np\.diff\(ts\[1:\]"},
            ),
        },
    }


def run_g4(
    cache_dir: Path,
    manifest: dict,
    audit_protocol: dict,
    hnu1_protocol: dict,
) -> dict:
    cfg = audit_protocol["gates"]["G4"]
    cohort = hnu1_protocol["cohort"]
    subjects = list(cohort["unseen_primary_subjects"]) + list(cohort["dev_subjects_excluded_from_primary"])
    sessions = list(cohort["history_sessions_ordered"]) + list(cohort["target_sessions"])
    metas_by_sub: dict[str, dict] = {}
    for sub in subjects:
        mp = Path(cache_dir) / f"{sub}_meta.json"
        if mp.exists():
            try:
                metas_by_sub[sub] = read_meta(cache_dir, sub)
            except Exception:
                pass
    g4a = audit_g4a(cache_dir, manifest, subjects, sessions)
    g4b = audit_g4b(metas_by_sub, subjects, sessions, cfg)
    g4c = audit_g4c(hnu1_protocol, metas_by_sub, subjects, sessions, cfg)
    sub_map = {"G4a": g4a, "G4b": g4b, "G4c": g4c}
    flags = [k for k, v in sub_map.items() if v["status"] == "flag"]
    undet = [k for k, v in sub_map.items() if v["status"] == "undetermined"]
    status = "flag" if flags else ("undetermined" if undet else "pass")
    return {
        "status": status,
        "flagged_subgates": flags,
        "undetermined_subgates": undet,
        "subgates": sub_map,
    }


# ---------------------------------------------------------------------------
# Gate summary
# ---------------------------------------------------------------------------


def summarize_gates(g1: dict, g2: dict, g3: dict, g4: dict) -> dict:
    rows = {
        "G1": g1.get("status", "undetermined"),
        "G2": g2.get("status", "undetermined"),
        "G3": g3.get("status", "undetermined"),
        "G4": g4.get("status", "undetermined"),
    }
    return {
        "schema": "magi_hg.hnu1_r_audit.gate_table.v1",
        "statuses": rows,
        "criteria": {
            "G1": "pass if G1a trend or G1b adjacency supported; else undetermined (no violation status per preregistration).",
            "G2": "pass if no leakage and index arithmetic correct; flag localizes any failed subgate.",
            "G3": "pass if influence dispersed, no quality-driven/matching attribution; flag lists flagged reason.",
            "G4": "pass if integrity + alignment qualified and static dummy-TR/tSNR audit clean; flag lists problem sessions/issues.",
        },
        "scored": False,
        "promotion": "none",
    }
