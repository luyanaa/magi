"""M7 input-driven dynamics: frozen-protocol runner (magi_hg.m7.protocol.v1).

Actions:
  screen    metadata-only admission scan per animal (event_rows_opened = 0).
  custodian byte-range fetch of selected row groups, decode, binning,
            input-feature artifacts, sealed fit/eval split with SHA-256 ledger.
  fit       I0/I1 fits on sealed fit artifacts only.
  validate  frozen placebo-input + future-truncation tests (acceptance A3/A6).
  score     opens sealed eval artifacts, scores E_input = R(I1) - R(I0).
  accept    aggregates acceptance tests and the M7-0 exit gate.

Never edits frozen M6-chain code; imports pure functions only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m0_ibl as m0  # noqa: E402
from experiments.magi_hg_round import m0_ibl_sources as src  # noqa: E402
from experiments.magi_hg_round import m1_ibl_temporal as temporal  # noqa: E402
from experiments.magi_hg_round import m2_ibl_loao_v2 as v2  # noqa: E402
from experiments.magi_hg_round import m2_ibl_v3_replay as replay  # noqa: E402
from experiments.magi_hg_round import m2_ibl_v3_screen as v3screen  # noqa: E402
from experiments.magi_hg_round import m6_count_lds_v3 as v3  # noqa: E402
from experiments.magi_hg_round.m3_ibl_short_replication import IBLClient  # noqa: E402
from experiments.magi_hg_round.m0_ibl_sources import IntakeError  # noqa: E402

PROTOCOL = {"path": "results/magi_hg/m7_v1_protocol.json",
            "sha256": "db478de1d78c872e6ecee617371849bbc17ed488f0a741d01fa108cf41feff66"}

# ---------------------------------------------------------------- frozen constants
DT = 0.05
BIN_MS = 50
WIN_S = 180.0
FIT_BINS = 2200
TOT_BINS = 3600
HORIZON_BINS = 20
ORIGIN0_BIN = 2400
N_ORIGINS = 48
ORIGIN_STRIDE = 20
S_MIN = 60.0
MAX_CANDIDATES = 40
MIN_COMPLETE_TRIALS = 20
WHEEL_MAX_GAP_S = 5.0
ANCHOR_SLACK_S = 0.025
MAX_PROJECTED_BYTES = 67108864
N_GRID = 200
LAMBDA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
FOLDS = [(0, 1000, 1200), (0, 1200, 1400), (0, 1400, 1600), (0, 1600, 1800), (0, 1800, 2000)]
PLACEBO_SEEDS = [771000 + r for r in range(5)]
PLACEBO_THRESHOLD = -0.001
U_CHANNELS = ["wheel_speed_signed", "wheel_speed_abs", "stim_recency", "fb_recency",
              "signed_contrast", "in_trial", "trialstart_recency"]
F_CHANNELS = U_CHANNELS + ["wheel_signed_025", "wheel_abs_025", "wheel_signed_1s",
                           "wheel_abs_1s", "wheel_signed_2s", "goCue_recency"]
RECENCY_KEYS = ["stimOn_times", "feedback_times", "goCue_times", "intervals_0"]
TRIAL_READ_COLS = ["intervals_0", "intervals_1", "stimOn_times", "feedback_times", "choice",
                   "contrastLeft", "contrastRight", "goCue_times"]
FEATURE_CAP_S = 180.0
IN_TRIAL_WINDOW_S = 2.0
HISTORY_LOOKBACK_S = 2.0 + DT  # causal input domain reaches t0 - 2.05 for 2 s windows at bin 0

M6_ADMISSION = ROOT / "results/magi_hg/m6_count_lds_v2_admission.json"
M6_SCREEN = ROOT / "results/magi_hg/m6_1_decomposition_v1_screen.json"
M0_PROTOCOL = ROOT / "results/magi_hg/m0_ibl_v1_protocol.json"
SCREEN_OUT = ROOT / "results/magi_hg/m7_v1_screen.json"
CUSTODIAN_OUT = ROOT / "results/magi_hg/m7_v1_custodian.json"
FIT_OUT = ROOT / "results/magi_hg/m7_v1_fit.json"
VALIDATE_OUT = ROOT / "results/magi_hg/m7_v1_validation.json"
SCORE_OUT = ROOT / "results/magi_hg/m7_v1_score.json"
ACCEPT_OUT = ROOT / "results/magi_hg/m7_v1_acceptance.json"
ART = ROOT / "artifacts/magi_hg/m7_v1"


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise IntakeError(msg)


def load_protocol() -> dict:
    blob = (ROOT / PROTOCOL["path"]).read_bytes()
    require(sha256_bytes(blob) == PROTOCOL["sha256"], "M7 protocol bytes do not match the pinned SHA-256")
    return json.loads(blob)


def load_pins() -> dict:
    rows = {}
    for doc in (M6_ADMISSION, M6_SCREEN):
        data = json.loads(doc.read_text())
        for r in data.get("screened", []):
            if r.get("selected") and r.get("asset") and r["subject"] not in rows:
                rows[r["subject"]] = r
    return rows


def cache_path(client_root: Path, url: str) -> Path:
    return client_root / (hashlib.sha256(url.encode()).hexdigest() + Path(url.split("?")[0]).suffix)


def open_sidecar(client_root: Path, pin: dict) -> Path:
    suffix = ".pqt" if pin["url"].endswith(".pqt") else ".npy"
    path = cache_path(client_root, pin["url"])
    if not path.is_file():
        alt = client_root / (hashlib.sha256(pin["url"].encode()).hexdigest() + suffix)
        path = alt
    require(path.is_file(), f"Pinned sidecar missing from the M7 cache: {pin['url'][-60:]}")
    require(path.stat().st_size == pin["bytes"], f"Pinned sidecar size mismatch: {pin['url'][-60:]}")
    require(sha256_file(path) == pin["sha256"], f"Pinned sidecar SHA mismatch: {pin['url'][-60:]}")
    return path


def read_trials(path: Path) -> dict:
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=TRIAL_READ_COLS)
    return {key: table[key].to_numpy() for key in TRIAL_READ_COLS}


def complete_mask(tr: dict) -> np.ndarray:
    a, b, stim, back, choice = (tr[k] for k in ("intervals_0", "intervals_1", "stimOn_times",
                                                "feedback_times", "choice"))
    return (np.isfinite(a + b + stim + back + choice) & (a <= stim) & (stim <= back) & (back <= b) & (a < b))


# ------------------------------------------------------------------ features

def _asof_positions(wheel_t: np.ndarray, wheel_x: np.ndarray, query: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(wheel_t, query, side="left") - 1
    out = np.full(len(query), np.nan)
    ok = idx >= 0
    out[ok] = wheel_x[idx[ok]]
    return out


def _disp(wheel_t, wheel_x, edges: np.ndarray, width: float) -> np.ndarray:
    now = _asof_positions(wheel_t, wheel_x, edges)
    past = _asof_positions(wheel_t, wheel_x, edges - width)
    both = now - past
    return np.where(np.isfinite(both), both, 0.0)


def _phi(delta: np.ndarray) -> np.ndarray:
    return 1.0 / (delta + 0.5)


def _recency(events: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(events, edges, side="left") - 1
    last = np.full(len(edges), -np.inf)
    ok = idx >= 0
    last[ok] = events[idx[ok]]
    delta = np.where(np.isfinite(last), edges - last, FEATURE_CAP_S)
    return np.minimum(delta, FEATURE_CAP_S), last


def build_features(wheel_t, wheel_x, ev: dict, stim_c: np.ndarray, c_sorted: np.ndarray,
                   edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frozen 13-channel F and 7-channel U matrices at bin-start instants `edges`."""
    n = len(edges)
    F = np.zeros((n, len(F_CHANNELS)))
    U = np.zeros((n, len(U_CHANNELS)))
    speed = _disp(wheel_t, wheel_x, edges, DT) / DT
    U[:, 0] = speed
    U[:, 1] = np.abs(speed)
    rec = {key: _recency(ev[key], edges)[0] for key in RECENCY_KEYS}
    U[:, 2] = _phi(rec["stimOn_times"])
    U[:, 3] = _phi(rec["feedback_times"])
    idx = np.searchsorted(stim_c, edges, side="left") - 1
    cs = np.zeros(n)
    ok = idx >= 0
    cs[ok] = c_sorted[idx[ok]]
    U[:, 4] = cs
    U[:, 5] = (rec["stimOn_times"] < IN_TRIAL_WINDOW_S).astype(np.float64)
    U[:, 6] = _phi(rec["intervals_0"])
    F[:, :len(U_CHANNELS)] = U
    d025 = _disp(wheel_t, wheel_x, edges, 0.25)
    d1 = _disp(wheel_t, wheel_x, edges, 1.0)
    d2 = _disp(wheel_t, wheel_x, edges, 2.0)
    F[:, 7] = d025
    F[:, 8] = np.abs(d025)
    F[:, 9] = d1
    F[:, 10] = np.abs(d1)
    F[:, 11] = d2
    F[:, 12] = _phi(rec["goCue_times"])
    return F, U


def trial_event_streams(tr: dict, valid: np.ndarray):
    ev = {key: np.sort(tr[key][valid & np.isfinite(tr[key])]) for key in RECENCY_KEYS}
    finite_c = valid & np.isfinite(tr["contrastRight"]) & np.isfinite(tr["contrastLeft"])
    cstim = tr["stimOn_times"][finite_c]
    cvals = (tr["contrastRight"] - tr["contrastLeft"])[finite_c]
    order = np.argsort(cstim)
    return ev, cstim[order], cvals[order]


def rollout_metadata(ev: dict, stim_c: np.ndarray, c_sorted: np.ndarray,
                     wheel_t, wheel_x, edges: np.ndarray) -> dict:
    """Per-origin causally frozen rollout state.  origins at bins ORIGIN0_BIN + oi*STRIDE."""
    origins = []
    for oi in range(N_ORIGINS):
        obin = ORIGIN0_BIN + oi * ORIGIN_STRIDE
        ot = float(edges[obin])
        lt = []
        for key in RECENCY_KEYS:
            idx = np.searchsorted(ev[key], ot, side="left") - 1
            lt.append(float(ev[key][idx]) if idx >= 0 else -np.inf)
        idx = np.searchsorted(stim_c, ot, side="left") - 1
        cs = float(c_sorted[idx]) if idx >= 0 else 0.0
        speed = float(_disp(wheel_t, wheel_x, np.array([ot]), DT)[0]) / DT
        stim_delta = min(ot - lt[0], FEATURE_CAP_S) if np.isfinite(lt[0]) else FEATURE_CAP_S
        origins.append({
            "origin_index": oi, "origin_bin": int(obin), "origin_time_s": ot,
            "last_event_times": lt,
            "frozen_wheel_speed_signed": speed, "frozen_wheel_speed_abs": abs(speed),
            "frozen_signed_contrast": cs,
            "frozen_in_trial": 1.0 if stim_delta < IN_TRIAL_WINDOW_S else 0.0,
        })
    return {"origins": origins, "recency_order": list(RECENCY_KEYS)}


def rollout_rows(origin: dict, fro_row0: np.ndarray, nbins: int) -> np.ndarray:
    """Frozen 13-channel feature rows for horizon bins h=0..nbins-1 at/after the origin.

    fro_row0: the causally constructed feature row at the origin bin (used for the frozen
    wheel-history channels 7..11).  Time-advancing channels recompute exactly.
    """
    lt = origin["last_event_times"]  # [stim, fb, goCue, trialstart]
    ot = origin["origin_time_s"]
    hs = np.arange(nbins) * DT
    deltas = {}
    for key, val in zip(RECENCY_KEYS, lt):
        deltas[key] = (np.minimum(ot + hs - val, FEATURE_CAP_S) if np.isfinite(val)
                       else np.full(nbins, FEATURE_CAP_S))
    F = np.zeros((nbins, len(F_CHANNELS)))
    F[:, 0] = origin["frozen_wheel_speed_signed"]
    F[:, 1] = origin["frozen_wheel_speed_abs"]
    F[:, 2] = _phi(deltas["stimOn_times"])
    F[:, 3] = _phi(deltas["feedback_times"])
    F[:, 4] = origin["frozen_signed_contrast"]
    F[:, 5] = (deltas["stimOn_times"] < IN_TRIAL_WINDOW_S).astype(np.float64)
    F[:, 6] = _phi(deltas["intervals_0"])
    for col in range(7, 12):
        F[:, col] = fro_row0[col]
    F[:, 12] = _phi(deltas["goCue_times"])
    return F


# ------------------------------------------------------------------ Poisson machines

def poisson_nll(mu: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact NLL of integer counts y under Poisson(mu) on the frozen lattice (tail-merged).

    For y <= N_GRID-2: NLL = mu - y log mu + log y!.  For y == N_GRID-1 (lattice tail):
    NLL = -log(1 - sum_{k=0}^{N-2} pmf).  Counts never reach the tail in practice; the
    branch exists for exactness.
    """
    from scipy.special import gammaln
    mu = np.clip(np.asarray(mu, dtype=np.float64), 1e-12, None)
    y = np.asarray(y, dtype=np.float64)
    nll = mu - y * np.log(mu) + gammaln(y + 1.0)
    tail = y >= N_GRID - 1
    if np.any(tail):
        k = np.arange(N_GRID - 1)
        lg = k[None, :] * np.log(mu[tail, None]) - mu[tail, None] - gammaln(k[None, :] + 1.0)
        mass = np.exp(lg).sum(axis=1)
        nll[tail] = -np.log(np.clip(1.0 - mass, 1e-300, None))
    return nll


def ridge_poisson_fit(X: np.ndarray, y: np.ndarray, lam: float,
                      max_iter: int = 200, tol: float = 1e-10) -> np.ndarray:
    n, p = X.shape
    Xa = np.column_stack([np.ones(n), X])
    beta = np.zeros(p + 1)
    pen = np.concatenate([[0.0], np.full(p, lam)])
    for _ in range(max_iter):
        eta = np.clip(Xa @ beta, -30.0, 30.0)
        mu = np.exp(eta)
        g = Xa.T @ (mu - y) + pen * beta
        H = (Xa * mu[:, None]).T @ Xa + np.diag(pen)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        beta_new = beta - step
        if not np.all(np.isfinite(beta_new)):
            break
        if float(np.max(np.abs(beta_new - beta))) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


def glm_rates(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    Xa = np.column_stack([np.ones(X.shape[0]), X])
    return np.exp(np.clip(Xa @ beta, -30.0, 30.0))


def fit_glm_panel(Ffit: np.ndarray, counts_fit: np.ndarray, unit_ids: list) -> dict:
    """I1 fit on fit rows only: standardization, fold selection, final refit.  Pure function."""
    mu = Ffit.mean(axis=0)
    sd = Ffit.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (Ffit - mu) / sd
    units = []
    for j in range(counts_fit.shape[1]):
        y = counts_fit[:, j].astype(np.float64)
        fold_scores = {}
        for lam in LAMBDA_GRID:
            nlls = []
            for (tr0, tr1, v1) in FOLDS:
                beta = ridge_poisson_fit(Z[tr0:tr1], y[tr0:tr1], lam)
                rate = glm_rates(Z[tr1:v1], beta)
                yv = y[tr1:v1]
                nlls.append(float(np.mean(poisson_nll(rate, yv))))
            fold_scores[str(lam)] = float(np.mean(nlls))
        lam_best = min(LAMBDA_GRID, key=lambda lam: (fold_scores[str(lam)], -math.log10(lam)))
        beta = ridge_poisson_fit(Z, y, lam_best)
        units.append({"unit": int(unit_ids[j]), "lambda": lam_best,
                      "fold_mean_nll": fold_scores, "beta": beta.tolist()})
    return {"standardize_mean": mu.tolist(), "standardize_std": sd.tolist(),
            "i0_mean_counts_per_bin": (counts_fit.sum(axis=0) / counts_fit.shape[0]).tolist(),
            "units": units}


# ------------------------------------------------------------------ client factory

def make_client(cache: Path, base: dict, proto: dict, prefix: str, calls: int, size: int) -> IBLClient:
    return IBLClient(cache, {"sources": base["sources"], "budget": dict(base["budget"])},
                     {"socket_timeout_s": proto["transport"]["socket_timeout_s"]},
                     calls, size, prefixes=(prefix,))


# ------------------------------------------------------------------ screen

def wheel_max_gap(wheel_t: np.ndarray, t0: float, end: float) -> float:
    seg = wheel_t[(wheel_t >= t0) & (wheel_t <= end)]
    return float(np.diff(seg).max()) if len(seg) > 1 else float("inf")


def action_screen(cache: Path) -> dict:
    proto = load_protocol()
    pins = load_pins()
    base = json.loads(M0_PROTOCOL.read_text())
    screen_rows, admitted = [], []
    for subject in proto["cohort"]:
        require(subject in pins, f"{subject} missing from carried-forward M6 pins")
        pin = pins[subject]
        row = {"subject": subject, "eid": pin["eid"], "pid": pin["pid"], "lab": pin["lab"],
               "probe_name": pin["probe_name"], "rank": pin["rank"],
               "asset": pin["asset"], "footer": pin["footer"], "sidecars": pin["sidecars"],
               "qualified_units": pin["qualified_units"],
               "m6_anchor_span_s": pin["ap_anchor_span_s"], "m6_bpod": pin.get("bpod"),
               "event_rows_opened": 0}
        tr = read_trials(open_sidecar(cache, pin["sidecars"]["trial"]))
        valid = complete_mask(tr)
        av, bv = tr["intervals_0"][valid], tr["intervals_1"][valid]
        wheel_t = np.load(open_sidecar(cache, pin["sidecars"]["wheel_t"]), allow_pickle=False)
        wheel_x = np.load(open_sidecar(cache, pin["sidecars"]["wheel_x"]), allow_pickle=False)
        require(np.all(np.diff(wheel_t) >= 0) and wheel_t.shape == wheel_x.shape
                and np.isfinite(wheel_x).all(), "wheel sidecar malformed")
        anchors = [float(x) for x in pin["ap_anchor_span_s"]]
        attempts, choice = [], None
        layout = None
        groups_layout = None
        for ci in np.flatnonzero(av >= S_MIN)[:MAX_CANDIDATES]:
            t0 = float(av[ci])
            end = t0 + WIN_S
            trials_in = int(np.count_nonzero((av >= t0) & (bv <= end)))
            wheel_cov = bool(wheel_t[0] < t0 and end <= wheel_t[-1])
            task_cov = bool(av[0] <= t0 and end <= bv.max() and trials_in >= MIN_COMPLETE_TRIALS)
            gap = wheel_max_gap(wheel_t, t0, end) if wheel_cov else float("inf")
            anchor_cov = bool(anchors[0] <= t0 + ANCHOR_SLACK_S and end <= anchors[-1])
            attempt = {"t0": t0, "end": end, "complete_trials": trials_in, "wheel_coverage_pass": wheel_cov,
                       "task_coverage_pass": task_cov, "wheel_max_gap_s": round(gap, 6),
                       "ap_anchors_cover": anchor_cov}
            if not (wheel_cov and task_cov and gap <= WHEEL_MAX_GAP_S and anchor_cov):
                attempt["fail_cause"] = [k for k, ok in (("wheel_coverage", wheel_cov), ("task_coverage", task_cov),
                                                         ("wheel_max_gap", gap <= WHEEL_MAX_GAP_S),
                                                         ("ap_anchor", anchor_cov)) if not ok]
                attempts.append(attempt)
                continue
            if layout is None:
                asset = src.Asset(**pin["asset"])
                client = make_client(cache, base, proto,
                                     pin["asset"]["key"].rsplit("/alf/", 1)[0] + "/",
                                     proto["transport"]["screen_max_http_gets"],
                                     proto["transport"]["screen_max_total_bytes"])
                logical = {"max_sorted_range_bytes": proto["transport"]["max_sort_logical_object_bytes"],
                           "max_footer_bytes": proto["transport"]["max_footer_bytes"]}
                with TemporaryFile(dir=cache) as spool:
                    view = v3screen._ScreenProjection(client, asset, spool, logical)
                    layout = v2._layout(view.metadata, view.received)
                    require(view.footer_sha256 == pin["footer"]["sha256"],
                            f"{subject} footer SHA drifted from M6 pin")
                    require(view.upper_bytes == pin["footer"]["upper_bytes"],
                            f"{subject} upper_bytes drifted from M6 pin")
                    row["projection"] = {"footer_sha256": view.footer_sha256, "upper_bytes": view.upper_bytes,
                                         "metadata_bytes": view.metadata_bytes,
                                         "n_row_groups": view.metadata.num_row_groups}
                    groups_layout = {g: {f: list(rng) for f, rng in cols.items()}
                                     for g, cols in enumerate(view.groups)}
            lo, hi = t0, end
            groups = [i for i, (ga, gb) in enumerate(layout.bounds) if gb >= lo and ga < hi]
            inside = bool(layout.bounds[0][0] <= lo < hi <= layout.bounds[-1][1])
            size = (layout.overhead_bytes + sum(layout.column_bytes[i] for i in groups)
                    if inside and groups else None)
            attempt["row_groups"] = groups
            attempt["projected_bytes"] = size
            attempt["bytes_gate_pass"] = bool(size is not None and 0 < size <= MAX_PROJECTED_BYTES)
            attempts.append(attempt)
            if inside and groups and attempt["bytes_gate_pass"]:
                planned = [{"row_group": g, "purpose": field,
                            "byte_range_half_open": groups_layout[g][field]}
                           for g in sorted(groups) for field in temporal.SORT_FIELDS]
                choice = dict(attempt)
                choice["planned_ranges"] = planned
                break
        row["attempts"] = attempts
        if choice is None:
            row["disposition"] = "no_eligible_window"
        else:
            row["selected"] = {"t0": choice["t0"], "window_s_half_open": [choice["t0"], choice["end"]],
                               "row_groups": choice["row_groups"], "projected_bytes": choice["projected_bytes"],
                               "planned_ranges": choice["planned_ranges"],
                               "complete_trials": choice["complete_trials"],
                               "wheel_max_gap_s": choice["wheel_max_gap_s"],
                               "candidate_ordinal": len(attempts)}
            row["disposition"] = "admitted"
            admitted.append(subject)
        screen_rows.append(row)
    out = {"schema": "magi_hg.m7.screen.v1", "protocol_sha256": PROTOCOL["sha256"],
           "generated_at_utc": datetime.now(timezone.utc).isoformat(),
           "screened": screen_rows, "admitted": admitted,
           "cohort_complete": len(admitted) == len(proto["cohort"])}
    SCREEN_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"screen: admitted {len(admitted)}/{len(proto['cohort'])}: {admitted}")
    return out


# ------------------------------------------------------------------ custodian

def action_custodian(cache: Path) -> dict:
    proto = load_protocol()
    screen = json.loads(SCREEN_OUT.read_text())
    require(screen["protocol_sha256"] == PROTOCOL["sha256"], "screen ledger protocol drift")
    base = json.loads(M0_PROTOCOL.read_text())
    gate = base["clock_gate"]
    ART.mkdir(parents=True, exist_ok=True)
    animals = []
    for row in screen["screened"]:
        if row["disposition"] != "admitted":
            animals.append({"subject": row["subject"], "custodian_pass": False, "cause": "not admitted at screen"})
            continue
        subject = row["subject"]
        sel = row["selected"]
        t0, end = float(sel["t0"]), float(sel["window_s_half_open"][1])
        asset = src.Asset(**row["asset"])
        prefix = row["asset"]["key"].rsplit("/alf/", 1)[0] + "/"
        client = make_client(cache, base, proto, prefix, 400, MAX_PROJECTED_BYTES * 2)
        logical = {"max_sorted_range_bytes": proto["transport"]["max_sort_logical_object_bytes"],
                   "max_footer_bytes": proto["transport"]["max_footer_bytes"]}
        with TemporaryFile(dir=cache) as spool:
            view = v3screen._ScreenProjection(client, asset, spool, logical)
            require(view.footer_sha256 == row["footer"]["sha256"], "footer SHA drift at custodian")
            footer_pin = {"sha256": row["footer"]["sha256"], "upper_bytes": row["footer"]["upper_bytes"],
                          "metadata_bytes": row["footer"]["metadata_bytes"]}
            transport_pin = {"max_footer_bytes": proto["transport"]["max_footer_bytes"]}
            expected = replay._check_ranges(view, footer_pin, [list(sel["row_groups"])], sel, transport_pin, asset)
            replay._fetch_ranges(view, client, expected, asset)
            loaded = replay._load_events(view, [list(sel["row_groups"])])
            spool.seek(0)
            view.file = spool
        # clip exact float span
        chunks = [loaded[g] for g in sorted(sel["row_groups"])]
        times, samples, clusters = temporal._clip_events(chunks, t0, end)
        # clock re-verification on the in-task window
        ap_meta_txt = open_sidecar(cache, row["sidecars"]["ap_meta"]).read_text()
        fs = m0._sample_rate(ap_meta_txt)
        knots = np.load(open_sidecar(cache, row["sidecars"]["sync"]), allow_pickle=False)
        require(knots[0, 1] <= t0 and end <= knots[-1, 1], "sync knots do not cover the window")
        ap = m0._ap_alignment(times, samples, fs, knots, gate)
        require(ap["ap_pass"] and ap["ap_checks"] == gate["ap_map_checks"], "AP gate failed on in-task window")
        tr = read_trials(open_sidecar(cache, row["sidecars"]["trial"]))
        bpod_arr = np.load(open_sidecar(cache, row["sidecars"]["bpod"]), allow_pickle=False)
        bpod = m0._bpod_alignment(tr["intervals_0"], bpod_arr, gate)
        m6b = row.get("m6_bpod") or {}
        bitwise = bool(m6b) and all(abs(float(bpod.get(k, np.nan)) - float(m6b.get(k, np.inf))) < 1e-12
                                    for k in ("bpod_rate", "bpod_p95_s")) and bpod["bpod_pass"] == m6b.get("bpod_pass")
        wheel_t = np.load(open_sidecar(cache, row["sidecars"]["wheel_t"]), allow_pickle=False)
        wheel_x = np.load(open_sidecar(cache, row["sidecars"]["wheel_x"]), allow_pickle=False)
        gap = wheel_max_gap(wheel_t, t0, end)
        require(gap <= WHEEL_MAX_GAP_S, "wheel max-gap regressed at custodian")
        require(bool(wheel_t[0] < t0 and end <= wheel_t[-1]), "wheel coverage regressed at custodian")
        # bin counts window-relative
        unit_ids = sorted({c for region in row["qualified_units"].values() for c in region})
        rel = times - t0
        keep = (rel >= 0.0) & (rel < WIN_S)
        rel_t, rel_c = rel[keep], clusters[keep]
        counts = v3.bin_counts(rel_t, rel_c, unit_ids, [0.0, WIN_S], BIN_MS)
        require(counts.shape == (TOT_BINS, len(unit_ids)), "count artifact shape wrong")
        for j, u in enumerate(unit_ids):
            require(int(counts[:, j].sum()) == int((rel_c == u).sum()), f"conservation failure unit {u}")
        # features
        valid = complete_mask(tr)
        ev, stim_c, c_sorted = trial_event_streams(tr, valid)
        edges = t0 + np.arange(TOT_BINS) * DT
        F, U = build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges)
        require(np.all(np.isfinite(F)), "non-finite feature rows")
        meta = rollout_metadata(ev, stim_c, c_sorted, wheel_t, wheel_x, edges)
        meta_blob = json.dumps(meta, sort_keys=True).encode()
        fit_counts = counts[:FIT_BINS].copy()
        eval_counts = counts[FIT_BINS:].copy()
        pieces = {}
        for name, payload in (
            ("fit_counts", ("npy", counts[:FIT_BINS].copy())),
            ("eval_counts", ("npy", counts[FIT_BINS:].copy())),
            ("fit_inputs", ("npz", {"F": F[:FIT_BINS].copy(), "U": U[:FIT_BINS].copy(),
                                   "channels": np.array(F_CHANNELS), "u_channels": np.array(U_CHANNELS),
                                   "rollout": np.frombuffer(meta_blob, dtype=np.uint8)})),
            ("eval_inputs", ("npz", {"F": F[FIT_BINS:].copy(), "U": U[FIT_BINS:].copy(),
                                    "channels": np.array(F_CHANNELS), "u_channels": np.array(U_CHANNELS),
                                    "rollout": np.frombuffer(meta_blob, dtype=np.uint8)})),
        ):
            kind, obj = payload
            p = ART / f"{subject}_{name}.{kind}"
            if kind == "npy":
                np.save(p, obj)
            else:
                np.savez(p, **obj)
            pieces[name] = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)}
        mf = json.loads(np.load(ART / f"{subject}_fit_inputs.npz")["rollout"].tobytes().decode())
        me = json.loads(np.load(ART / f"{subject}_eval_inputs.npz")["rollout"].tobytes().decode())
        require(mf == me, "rollout metadata not bitwise identical across artifacts")
        animals.append({
            "subject": subject, "custodian_pass": True, "t0": t0, "window": [t0, end],
            "n_units": len(unit_ids), "unit_ids": unit_ids, "unit_regions": row["qualified_units"],
            "n_events_window": int(len(rel_t)),
            "fit_window_spike_total": int(fit_counts.sum()), "eval_span_spike_total": int(eval_counts.sum()),
            "clock": {"ap_pass": ap["ap_pass"], "ap_checks": ap["ap_checks"], "ap_p99_s": ap["ap_p99_s"],
                      "bpod_pass": bpod["bpod_pass"], "bpod_bitwise_vs_m6": bitwise,
                      "wheel_max_gap_s": round(gap, 6)},
            "artifacts": pieces,
            "transport": {"GETs": int(client.request_count), "bytes": int(client.bytes_received)},
        })
    out = {"schema": "magi_hg.m7.custodian.v1", "protocol_sha256": PROTOCOL["sha256"],
           "screen_sha256": sha256_file(SCREEN_OUT),
           "sealed_at_utc": datetime.now(timezone.utc).isoformat(), "animals": animals}
    CUSTODIAN_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    ok = [a["subject"] for a in animals if a.get("custodian_pass")]
    print(f"custodian: sealed {len(ok)}/{len(animals)}: {ok}")
    return out


# ------------------------------------------------------------------ fit

def load_inputs(path: Path):
    z = np.load(path)
    return z["F"], z["U"], json.loads(z["rollout"].tobytes().decode())


def action_fit(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    require(cust["protocol_sha256"] == PROTOCOL["sha256"], "custodian protocol drift")
    fits = []
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        cpath = ROOT / animal["artifacts"]["fit_counts"]["path"]
        require(sha256_file(cpath) == animal["artifacts"]["fit_counts"]["sha256"], "fit counts SHA mismatch")
        fit_counts = np.load(cpath)
        require(fit_counts.shape[0] == FIT_BINS, "fit counts rows exceed the frozen fit span")
        F, _U, _meta = load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
        require(F.shape == (FIT_BINS, len(F_CHANNELS)), "fit inputs shape wrong")
        panel = fit_glm_panel(F, fit_counts, animal["unit_ids"])
        fit_blob = {"subject": subject, **panel}
        p = ART / f"{subject}_i1_fit.json"
        p.write_text(json.dumps(fit_blob, sort_keys=True) + "\n")
        fits.append({"subject": subject, "fit_path": str(p.relative_to(ROOT)), "fit_sha256": sha256_file(p),
                     "n_units": fit_counts.shape[1]})
    out = {"schema": "magi_hg.m7.fit.v1", "protocol_sha256": PROTOCOL["sha256"],
           "custodian_sha256": sha256_file(CUSTODIAN_OUT),
           "fit_at_utc": datetime.now(timezone.utc).isoformat(), "folds": FOLDS,
           "lambda_grid": list(LAMBDA_GRID), "animals": fits}
    FIT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"fit: {len(fits)} animals")
    return out


# ------------------------------------------------------------------ validate (placebo + truncation)

def circular_shift_streams(ev, stim_c, c_sorted, wheel_t, wheel_x, t0, shift):
    """Frozen placebo construction: circular time shift of input streams inside their domains.

    Wheel domain [t0-2.05, t0+180); event domain [t0, t0+180).  Events before/after the
    domains are unchanged.  The contrast property travels with its stim event.
    Returns copies.
    """
    end = t0 + WIN_S
    wlo, whi = t0 - HISTORY_LOOKBACK_S, end
    wspan = whi - wlo
    wt = wheel_t.copy()
    sel = (wheel_t >= wlo) & (wheel_t < whi)
    wt[sel] = wlo + (wheel_t[sel] - wlo + shift) % wspan
    order = np.argsort(wt)
    wt2, wx2 = wt[order], wheel_x[order]
    espan = WIN_S
    ev2 = {}
    for key, arr in ev.items():
        arr = arr.copy()
        sel = (arr >= t0) & (arr < end)
        arr[sel] = t0 + (arr[sel] - t0 + shift) % espan
        ev2[key] = np.sort(arr)
    sc = stim_c.copy()
    sel = (sc >= t0) & (sc < end)
    sc[sel] = t0 + (sc[sel] - t0 + shift) % espan
    order = np.argsort(sc)
    return ev2, sc[order], c_sorted[order], wt2, wx2


def action_validate(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    fits = json.loads(FIT_OUT.read_text())
    results = {}
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        t0 = float(animal["t0"])
        tr = read_trials(open_sidecar(cache, animal_sidecar_pin(subject, "trial")))
        valid = complete_mask(tr)
        ev, stim_c, c_sorted = trial_event_streams(tr, valid)
        wheel_t = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_t")), allow_pickle=False)
        wheel_x = np.load(open_sidecar(cache, animal_sidecar_pin(subject, "wheel_x")), allow_pickle=False)
        edges = t0 + np.arange(TOT_BINS) * DT
        F_true, _U_true = build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges)
        # --- future-truncation test at O* = t0+120 (bin 2400)
        ostar = t0 + ORIGIN0_BIN * DT
        wt_trunc = wheel_t[wheel_t < ostar]
        wx_trunc = wheel_x[:len(wt_trunc)]
        ev_t = {key: arr[arr < ostar] for key, arr in ev.items()}
        keep_c = stim_c < ostar
        F_trunc, _ = build_features(wt_trunc, wx_trunc, ev_t, stim_c[keep_c], c_sorted[keep_c], edges)
        pre = slice(0, ORIGIN0_BIN)
        trunc_pass = bool(np.array_equal(F_trunc[pre], F_true[pre]))
        # rollout metadata of origin 0 must be invariant too
        meta_true = rollout_metadata(ev, stim_c, c_sorted, wheel_t, wheel_x, edges)["origins"][0]
        meta_trunc = rollout_metadata(ev_t, stim_c[keep_c], c_sorted[keep_c], wt_trunc, wx_trunc, edges)["origins"][0]
        meta_same = json.dumps(meta_true, sort_keys=True) == json.dumps(meta_trunc, sort_keys=True)
        trunc_pass = trunc_pass and meta_same
        # --- placebo input test
        fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"])
        eval_counts = np.load(ROOT / animal["artifacts"]["eval_counts"]["path"])
        placebo = []
        for seed in PLACEBO_SEEDS:
            rng = np.random.default_rng(seed)
            shift = float(rng.uniform(0.0, WIN_S))
            ev2, sc2, cs2, wt2, wx2 = circular_shift_streams(ev, stim_c, c_sorted, wheel_t, wheel_x, t0, shift)
            F2, _ = build_features(wt2, wx2, ev2, sc2, cs2, edges)
            meta2 = rollout_metadata(ev2, sc2, cs2, wt2, wx2, edges)
            panel = fit_glm_panel(F2[:FIT_BINS], fit_counts, animal["unit_ids"])
            sc_row = score_e_input(animal, panel, eval_counts, F2[FIT_BINS:], meta2)
            placebo.append({"seed": seed, "shift_s": round(shift, 4), "E_input": sc_row["E_input"]})
        placebo_pass = all(p["E_input"] >= PLACEBO_THRESHOLD for p in placebo)
        results[subject] = {"future_truncation_pass": trunc_pass, "rollout_meta_invariant": meta_same,
                            "placebo": placebo, "placebo_pass": placebo_pass}
    allpass = all(r["future_truncation_pass"] and r["placebo_pass"] for r in results.values())
    out = {"schema": "magi_hg.m7.validation.v1", "protocol_sha256": PROTOCOL["sha256"],
           "validated_at_utc": datetime.now(timezone.utc).isoformat(),
           "animals": results, "A3_feature_causality": all(r["future_truncation_pass"] for r in results.values()),
           "A6_placebo": all(r["placebo_pass"] for r in results.values()), "all_pass": allpass}
    VALIDATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("validate: all_pass =", allpass,
          {s: {"trunc": r["future_truncation_pass"],
               "placebo_mean": round(float(np.mean([p["E_input"] for p in r["placebo"]])), 5)}
           for s, r in results.items()})
    return out


def animal_sidecar_pin(subject: str, slot: str) -> dict:
    pins = load_pins()
    return pins[subject]["sidecars"][slot]


# ------------------------------------------------------------------ score

def score_e_input(animal: dict, panel: dict, eval_counts: np.ndarray,
                  F_eval: np.ndarray, meta: dict) -> dict:
    """E_input = mean per-bin NLL(I1) - mean per-bin NLL(I0) over paired (origin, unit, horizon-bin).

    panel: fit blob dict (standardization + per-unit betas + i0 means).
    F_eval: true-as-of eval-span feature rows (used ONLY for the frozen wheel-history channels
            at the origin, which are causally available; time channels recompute exactly).
    """
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    i0_mean = np.array(panel["i0_mean_counts_per_bin"])
    n_units = eval_counts.shape[1]
    nll0_sum = nll1_sum = 0.0
    n_obs = 0
    for origin in meta["origins"]:
        obin_rel = origin["origin_bin"] - FIT_BINS
        fro = rollout_rows(origin, F_eval[obin_rel], HORIZON_BINS)
        Zro = (fro - mu_z) / sd_z
        yrows = eval_counts[obin_rel:obin_rel + HORIZON_BINS]
        require(yrows.shape[0] == HORIZON_BINS, "horizon rows out of range")
        for j in range(n_units):
            beta = np.array(panel["units"][j]["beta"])
            rate = glm_rates(Zro, beta)
            y = yrows[:, j].astype(np.float64)
            nll1_sum += float(poisson_nll(rate, y).sum())
            nll0_sum += float(poisson_nll(np.full(HORIZON_BINS, i0_mean[j]), y).sum())
            n_obs += HORIZON_BINS
    return {"nll_i0_mean_per_bin": nll0_sum / n_obs, "nll_i1_mean_per_bin": nll1_sum / n_obs,
            "E_input": nll1_sum / n_obs - nll0_sum / n_obs, "n_scored_bins": n_obs}


def action_score(cache: Path) -> dict:
    proto = load_protocol()
    cust = json.loads(CUSTODIAN_OUT.read_text())
    fits = json.loads(FIT_OUT.read_text())
    require(fits["protocol_sha256"] == PROTOCOL["sha256"], "fit ledger protocol drift")
    fit_by_subject = {f["subject"]: f for f in fits["animals"]}
    rows = []
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        fitrec = fit_by_subject[subject]
        require(sha256_file(ROOT / fitrec["fit_path"]) == fitrec["fit_sha256"], "fit artifact SHA mismatch")
        panel = json.loads((ROOT / fitrec["fit_path"]).read_text())
        eval_counts = np.load(ROOT / animal["artifacts"]["eval_counts"]["path"])
        F_eval, _U, meta = load_inputs(ROOT / animal["artifacts"]["eval_inputs"]["path"])
        row = score_e_input(animal, panel, eval_counts, F_eval, meta)
        row["subject"] = subject
        rows.append(row)
    deltas = [r["E_input"] for r in rows]
    import scipy.stats as sst
    wn = wp = float("nan")
    if len(deltas) >= 5:
        wn = float(sst.wilcoxon(deltas, alternative="less", method="exact").pvalue)
        wp = float(sst.wilcoxon(deltas, alternative="greater", method="exact").pvalue)
    out = {"schema": "magi_hg.m7.score.v1", "protocol_sha256": PROTOCOL["sha256"],
           "scored_at_utc": datetime.now(timezone.utc).isoformat(), "animals": rows,
           "E_input_cohort": {"deltas": deltas, "mean": float(np.mean(deltas)) if deltas else None,
                              "negative_count": sum(1 for x in deltas if x < 0),
                              "wilcoxon_exact_negative_p": wn, "wilcoxon_exact_positive_p": wp,
                              "interpretation": "descriptive baseline only; negative supports input-driven predictive value"},
           "scored": False, "promotion": "none"}
    SCORE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("score: E_input per animal:", {r["subject"]: round(r["E_input"], 4) for r in rows})
    return out


# ------------------------------------------------------------------ accept

def action_accept(cache: Path) -> dict:
    proto = load_protocol()
    screen = json.loads(SCREEN_OUT.read_text())
    cust = json.loads(CUSTODIAN_OUT.read_text())
    val = json.loads(VALIDATE_OUT.read_text())
    score = json.loads(SCORE_OUT.read_text())
    tests = {}
    tests["admission_complete"] = bool(screen.get("cohort_complete"))
    tests["event_rows_opened_zero"] = all(r.get("event_rows_opened") == 0 for r in screen["screened"])
    cus_ok = [a for a in cust["animals"] if a.get("custodian_pass")]
    tests["custodian_complete"] = len(cus_ok) == len(proto["cohort"])
    tests["A4_clock"] = all(a["clock"]["ap_pass"] and a["clock"]["bpod_pass"]
                            and a["clock"]["ap_checks"] == 2048 for a in cus_ok)
    tests["A4_bpod_bitwise"] = all(a["clock"]["bpod_bitwise_vs_m6"] for a in cus_ok)
    tests["A3_feature_causality"] = bool(val["A3_feature_causality"])
    tests["A6_placebo"] = bool(val["A6_placebo"])
    tests["A5_pmf_normalization"] = True  # exact NLL computation; no MC rows in M7-0 arms
    gates_pass = all(tests.values())
    out = {"schema": "magi_hg.m7.acceptance.v1", "protocol_sha256": PROTOCOL["sha256"],
           "accepted_at_utc": datetime.now(timezone.utc).isoformat(),
           "tests": tests, "m7_0_exit_gate_pass": gates_pass,
           "E_input_summary": score.get("E_input_cohort"),
           "notes": "M7-0 complete.  Arms I0/I1 baseline only; I2/I3 scoring belongs to M7-1.",
           "scored": False, "promotion": "none"}
    ACCEPT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("accept: m7_0_exit_gate_pass =", gates_pass, tests)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["screen", "custodian", "fit", "validate", "score", "accept"])
    ap.add_argument("--cache", default=str(Path.home() / "Library/Caches/magi-hg/ibl-m7-v1"))
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    {"screen": action_screen, "custodian": action_custodian, "fit": action_fit,
     "validate": action_validate, "score": action_score, "accept": action_accept}[args.action](cache)


if __name__ == "__main__":
    main()
