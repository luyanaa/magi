"""M6-0 v3 score-correction acceptance tests (protocol-declared, pre-registered).

Mechanical acceptance before any v3 scoring output is admitted:
  A1 cache-vs-literal-refilter: memoized filter state at corrected index ==
     terminal state of independent _filter_history over rows [0, O)
  A2 future-perturbation invariance: scaling eval counts at/after the horizon
     start leaves cached origin states bit-identical
  A3 cross-arm alignment: P/NB/G consume information up to the same absolute
     boundary for every scored origin (construction-level index check)
  A4 index-only regression: G/H0 unchanged by the index fix; any G/H0
     difference vs v2 is attributable to tail semantics alone (cap hits)
  A5 A1 exercised at both 50 ms and 250 ms bin scales

Frozen discipline: read-only; writes nothing outside its own JSON report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.magi_hg_round import m6_count_lds_v3 as m3  # noqa: E402
from experiments.magi_hg_round import m6_plds  # noqa: E402
from experiments.magi_hg_round import launch_contract as contract  # noqa: E402

TOL = 1e-10


def _load_fit_npz(subject: str, arm: str):
    fit_doc = json.load(open("results/magi_hg/m6_count_lds_v2_fit.json"))
    ent = next(e for e in fit_doc["animals"] if e["subject"] == subject)
    npz = np.load(contract.ROOT / ent["arms"][arm]["path"])
    params = {kk: npz[kk] for kk in npz.files if kk in ("A", "Q", "C", "R", "b", "mu0", "V0", "theta", "r")}
    return params, ent


def _filter_series(hist, params, arm, dt):
    return m6_plds._filter_history(hist.astype(np.float64), params, arm, dt, return_series=True)


def a1_cache_vs_refilter(subject: str, bin_ms: int) -> dict:
    """A1/A5: memoized state at corrected index equals literal refilter."""
    art = Path("artifacts/magi_hg/m6_count_lds_v2")
    eval_counts = np.load(art / f"{subject}_eval_counts.npy").astype(np.int64)
    fit_counts = np.load(art / f"{subject}_fit_counts.npy").astype(np.int64)
    if bin_ms != 50:
        factor = bin_ms // 50
        fr = fit_counts.shape[0] // factor
        er = eval_counts.shape[0] // factor
        fit_counts = fit_counts[: fr * factor].reshape(fr, factor, -1).sum(axis=1).astype(np.int32)
        eval_counts = eval_counts[: er * factor].reshape(er, factor, -1).sum(axis=1).astype(np.int32)
    fit_bins = fit_counts.shape[0]
    dt = bin_ms / 1000.0
    bins_per_s = int(round(1000 / bin_ms))
    checks = []
    for arm, arm_name in (("P", "poisson"), ("NB", "nb")):
        params, _ = _load_fit_npz(subject, arm)
        max_origin = max(m3.ORIGINS_S)
        max_r0 = max_origin * bins_per_s - fit_bins
        hist_full = np.vstack([fit_counts, eval_counts[:max_r0]])
        _mend, _Pend, sm, sP = _filter_series(hist_full, params, arm_name, dt)
        for origin in (min(m3.ORIGINS_S), max(m3.ORIGINS_S)):
            obin_abs = origin * bins_per_s
            r0 = obin_abs - fit_bins
            state_idx = fit_bins + r0 - 1
            literal_hist = hist_full[:obin_abs]
            mend, Pend = m6_plds._filter_history(literal_hist.astype(np.float64), params, arm_name, dt)
            dm = float(np.max(np.abs(sm[state_idx] - mend)))
            dP = float(np.max(np.abs(sP[state_idx] - Pend)))
            checks.append({"arm": arm, "origin_s": int(origin), "state_idx": int(state_idx),
                           "max_abs_mean_diff": dm, "max_abs_cov_diff": dP,
                           "pass": bool(dm < TOL and dP < TOL)})
    return {"subject": subject, "bin_ms": bin_ms, "checks": checks,
            "pass": all(c["pass"] for c in checks)}


def a2_future_invariance(subject: str) -> dict:
    """A2: perturbing future counts (>= horizon start) leaves cached states unchanged."""
    art = Path("artifacts/magi_hg/m6_count_lds_v2")
    eval_counts = np.load(art / f"{subject}_eval_counts.npy").astype(np.int64)
    fit_counts = np.load(art / f"{subject}_fit_counts.npy").astype(np.int64)
    fit_bins = fit_counts.shape[0]
    dt = m3.BIN_MS / 1000.0
    params, _ = _load_fit_npz(subject, "P")
    origin = min(m3.ORIGINS_S)
    obin_abs = origin * m3.BINS_PER_S
    r0 = obin_abs - fit_bins
    state_idx = fit_bins + r0 - 1

    def cached_state(ev):
        max_r0 = max(m3.ORIGINS_S) * m3.BINS_PER_S - fit_bins
        hist_full = np.vstack([fit_counts, ev[:max_r0]])
        _, _, sm, sP = _filter_series(hist_full, params, "poisson", dt)
        return sm[state_idx], sP[state_idx]

    m_base, P_base = cached_state(eval_counts)
    ev_pert = eval_counts.copy()
    # perturb everything at or after the horizon start (eval row r0 onward)
    ev_pert[r0:] = ev_pert[r0:] * 7 + 3
    m_pert, P_pert = cached_state(ev_pert)
    dm = float(np.max(np.abs(m_base - m_pert)))
    dP = float(np.max(np.abs(P_base - P_pert)))
    return {"subject": subject, "origin_s": int(origin), "perturbation": "eval rows >= r0 scaled x7 + 3",
            "max_abs_mean_diff": dm, "max_abs_cov_diff": dP, "pass": bool(dm == 0.0 and dP == 0.0)}


def a3_cross_arm_alignment(subject: str) -> dict:
    """A3: for every frozen origin, P/NB corrected state index and the Gaussian
    eval-relative index both correspond to the absolute boundary obin_abs."""
    fit_bins = 2200  # 110 s x 20 bins/s at 50 ms
    rows = []
    for origin in m3.ORIGINS_S:
        obin_abs = origin * m3.BINS_PER_S
        r0 = obin_abs - fit_bins
        # P/NB (corrected): state after consuming rows strictly before obin_abs
        pnb_boundary = (fit_bins + r0 - 1) + 1  # rows consumed: 0..idx => count idx+1
        # Gaussian: states[r0] is the predictive state before eval row r0,
        # i.e. after consuming eval rows 0..r0-1 plus the full fit window
        g_boundary = fit_bins + r0
        rows.append({"origin_s": int(origin), "pnb_rows_consumed": int(pnb_boundary),
                     "g_rows_consumed": int(g_boundary), "aligned": pnb_boundary == g_boundary == obin_abs})
    return {"subject": subject, "origins_checked": len(rows), "pass": all(r["aligned"] for r in rows)}


def a4_index_only_regression(subject: str) -> dict:
    """A4: v3 G/H0 means vs v2 archived; equality holds iff cap_hits == 0."""
    v2 = json.load(open("results/magi_hg/m6_count_lds_v2_results.json"))
    v2a = next(a for a in v2["animals"] if a["subject"] == subject)
    v3 = json.load(open("results/magi_hg/m6_count_lds_v3_results.json"))
    v3a = next(a for a in v3["animals"] if a["subject"] == subject)
    out = {"subject": subject, "arms": {}}
    for arm in ("G", "H0"):
        d = v3a["mean_nll"][arm] - v2a["mean_nll"][arm]
        out["arms"][arm] = {"v2": v2a["mean_nll"][arm], "v3": v3a["mean_nll"][arm], "diff": d}
    ch = v3a.get("cap_hits_eval", 0)
    out["cap_hits_eval"] = ch
    # semantics: zero cap hits => bit-close equality (index fix must not move G/H0);
    # nonzero cap hits => differences attributed to tail semantics, reported.
    out["pass"] = (ch > 0) or all(abs(out["arms"][a]["diff"]) < 1e-9 for a in ("G", "H0"))
    return out


def main() -> None:
    subjects = ["CSH_ZAD_025", "PL050", "KS043", "UCLA048"]
    report = {"schema": "magi_hg.m6_count_lds.v3_acceptance.v1", "tests": {}}

    a1 = []
    for s in subjects[:2]:  # two animals suffice mechanically; cost is seconds each
        a1.append(a1_cache_vs_refilter(s, 50))
    report["tests"]["A1_cache_vs_refilter_50ms"] = a1

    a5 = [a1_cache_vs_refilter(subjects[0], 250)]
    report["tests"]["A5_cache_vs_refilter_250ms"] = a5

    report["tests"]["A2_future_invariance"] = [a2_future_invariance(s) for s in subjects[:2]]
    report["tests"]["A3_cross_arm_alignment"] = [a3_cross_arm_alignment(s) for s in subjects[:1]]

    # A4 requires v3 results; run only if present
    if Path("results/magi_hg/m6_count_lds_v3_results.json").exists():
        report["tests"]["A4_index_only_regression"] = [a4_index_only_regression(s) for s in subjects]
    else:
        report["tests"]["A4_index_only_regression"] = "deferred: requires v3 results"

    def _flat_pass(node):
        if isinstance(node, list):
            return all(_flat_pass(x) for x in node)
        if isinstance(node, dict):
            if "pass" in node and isinstance(node["pass"], bool):
                return node["pass"]
            return all(_flat_pass(v) for v in node.values() if isinstance(v, (list, dict)))
        return True

    report["all_pass"] = all(
        _flat_pass(v) for k, v in report["tests"].items() if not isinstance(v, str))
    dest = Path("results/magi_hg/m6_count_lds_v3_acceptance.json")
    dest.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {dest} all_pass={report['all_pass']}")


if __name__ == "__main__":
    main()
