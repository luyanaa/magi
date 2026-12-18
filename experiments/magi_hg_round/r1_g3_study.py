"""Wave 1 · Experiment 1 (R1 + G3.1/G3.2): Predictive subspace comparison & posterior-init study.

Evaluates five strictly causal latent representation learners:
  (pca, tde_pca, rrr, cca, subspace_id)
across latent dimensions on:
  - Palieri development zebrafish (5112020_f0_ok, 5112020_f1_ok; d in {16,32,64,128})
  - IBL existing development mice (6 mice, 40 locked units; d in {4,8,16,32,40} + delay d=64)

Measures G3.1 non-causal OBS-oracle floor, deterministic multi-horizon forecast MSE,
and G3.2 stochastic rollout under point_init vs kf_point_init vs kf_posterior_init N(z0, P0).
Strict development provenance; zero new animals; no Blind-6 / salt / taxis access.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.client import IncompleteRead
from importlib.metadata import version
# Warm pyarrow's native runtime at process start, before ANY heap churn.
# Evidence: in the real run, first-time pyarrow import after the zebrafish
# phase (~2.4 GB HDF5-plugin/LAPACK churn) segfaulted inside pyarrow/__init__
# native initialization; in the first attempt, concurrent cold import inside
# ThreadPoolExecutor workers crashed in the import machinery. Importing here
# keeps both hazards impossible and costs nothing at runtime.
import pyarrow as _pyarrow_warm  # noqa: F401,E402
import pyarrow.parquet as _pyarrow_parquet_warm  # noqa: F401,E402
from pyarrow import ArrowInvalid as _ArrowInvalidWarm  # noqa: F401,E402

import json
import math
from pathlib import Path
import platform
from ssl import SSLEOFError
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from decoder import predictive_subspaces as ps
from . import launch_contract as contract
from . import m3_ibl_abc as m3abc
from . import m3_ibl_abc_neural as m3neural
from . import m3_ibl_launch as legacy
from . import m3_ibl_launch_intake as intake
from ..zebrafish_v2_round import (
    pg1_structured_ou as pg1,
    pg2_slow_fast_generation as pg2,
    z1_p_preprocessing_causality as z1p,
)

PROTOCOL = {
    "path": "results/magi_hg/r1_g3_v1_protocol.json",
    "sha256": "73e6556bbb8b2407e3ad23ceda2cbbed927e57c134046f8029aeb6ba343eca2a",
    "commit": "6928cedc3a5a7c61cccaae8e8036bf2d245099d5",
}
SCHEMA = "magi_hg.r1_g3.results.v1"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_frozen_parents(proto: dict) -> tuple[dict, dict, dict, dict, dict]:
    parents = proto["parents"]
    pg1_p = contract.pinned_json(parents["pg1_protocol"])
    pg2_p = contract.pinned_json(parents["pg2_protocol"])
    pg2_r = contract.pinned_json(parents["pg2_results"])
    pg2_d = contract.pinned_json(parents["pg2_d_results"])
    m3_p = contract.pinned_json(parents["m3_abc_protocol"])
    return pg1_p, pg2_p, pg2_r, pg2_d, m3_p


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj}")


def _verify_causality_five_methods(
    x_raw: np.ndarray,
    fit_stop: int,
    cut: int,
    *,
    l_past: int,
    h_fut: int,
    d: int,
    model_cfg: dict,
    causal_arm: str | None = None,
    dt_s: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Verify exact prefix invariance (`max_abs_diff == 0.0`) up to `cut` across all 5 methods."""
    base = np.asarray(x_raw, dtype=np.float64).copy()
    pert = base.copy()
    pert[cut + 1:] += 1e5

    if causal_arm is not None:
        base_in = z1p.preprocess_arm(base, causal_arm, fit_stop, dt_s=dt_s)
        pert_in = z1p.preprocess_arm(pert, causal_arm, fit_stop, dt_s=dt_s)
    else:
        base_in, pert_in = base, pert

    ws = ps.prepare_subspace_workspace(
        base_in[:fit_stop],
        l_past=l_past,
        h_fut=h_fut,
        ridge=model_cfg["ridge"],
        scale_floor=model_cfg["scale_floor"],
        max_d=d,
    )
    y_dummy = base_in[:fit_stop, :2]
    report: dict[str, dict[str, Any]] = {}
    for method in ps.METHODS:
        enc = ps.fit_subspace_encoder(base_in[:fit_stop], method, d, l_past=l_past, h_fut=h_fut, workspace=ws)
        ssm = ps.fit_latent_ssm(
            enc,
            base_in[:fit_stop],
            y_dummy,
            var_ridge=model_cfg["var_ridge"],
            spectral_cap=model_cfg["spectral_cap"],
            noise_floor=model_cfg["noise_floor"],
        )
        zb = enc.transform(base_in)
        zp = enc.transform(pert_in)
        enc_diff = float(np.max(np.abs(zb[:cut + 1] - zp[:cut + 1])))
        fb, pb = ps.filter_context(ssm, base_in[fit_stop:cut + 1])
        fp, pp = ps.filter_context(ssm, pert_in[fit_stop:cut + 1])
        kf_diff = float(np.max(np.abs(fb - fp)))
        cov_diff = float(np.max(np.abs(pb - pp)))
        passed = enc_diff == 0.0 and kf_diff == 0.0 and cov_diff == 0.0
        _require(passed, f"Causality failure for {method}: enc={enc_diff}, kf={kf_diff}, cov={cov_diff}")
        report[method] = {
            "strictly_causal": passed,
            "encoder_max_abs_diff": enc_diff,
            "kf_state_max_abs_diff": kf_diff,
            "kf_cov_max_abs_diff": cov_diff,
        }
    return report


def _window_energy_metrics(sampled: np.ndarray, truth: np.ndarray, ref_stats: dict, scoring: dict) -> dict[str, float]:
    return pg2._score(pg2._ensemble(sampled, scoring), truth, ref_stats)


def _early_metrics(sampled: np.ndarray, truth: np.ndarray, early_steps: int, scoring: dict) -> dict[str, float]:
    early_cfg = {**scoring, "lags_frames": [min(2, max(1, early_steps - 1))]}
    early_ref = pg2._path_statistics(truth[None, :early_steps, :], early_cfg)
    s = pg2._score(pg2._ensemble(sampled[:, :early_steps, :], early_cfg), truth[:early_steps], early_ref)
    return {
        "early_path_es": float(s["path_es"]),
        "early_amplitude": float(s["amplitude"]),
        "early_spatial_cov": float(s["spatial_cov"]),
    }


def _run_zebrafish_fish(
    fish_idx: int,
    fish_id: str,
    proto: dict,
    pg1_proto: dict,
    pg2_proto: dict,
    pg2_d: dict,
) -> dict[str, Any]:
    zcfg = proto["zebrafish"]
    mcfg = proto["model"]
    cache_dir = Path(zcfg["cache_dir"])
    raw_ctx, raw_probes, provenance = pg1._read_development_fish(cache_dir, pg1_proto["data"], fish_idx)
    fit_stop = int(zcfg["fit_frames"][1])
    embargo_start = int(zcfg["embargo_frames"][0])
    eval_split = list(zcfg["eval_frames"])
    frames = int(zcfg["rollout_frames"])
    early = int(zcfg["early_frames"])
    draws = int(zcfg["draws"])
    horizons = [int(h) for h in zcfg["forecast_horizons"]]
    scoring = pg2_proto["scoring"]

    origins = pg2._origins(eval_split, frames, int(zcfg["origins_per_fish"]))
    probe_fit_raw = raw_probes[:fit_stop]
    probe_mean = probe_fit_raw.mean(axis=0, dtype=np.float64)
    probe_sd = np.maximum(probe_fit_raw.std(axis=0, dtype=np.float64), mcfg["scale_floor"])
    probe_std = (raw_probes - probe_mean) / probe_sd
    probe_fit = probe_std[:fit_stop]

    truths = [(probe_std[o + 1:o + 1 + frames], pg2._path_statistics(probe_std[None, o + 1:o + 1 + frames, :], scoring)) for o in origins]

    # Reference PG2-D 64-slot OBS-oracle path_es (slow_fast)
    pg2_d_oracle = float(pg2_d["fish"][fish_id]["budgets"]["64"]["diagnostics"]["d1_obs_oracle"]["slow_fast"]["conditional"]["mean"]["path_es"])

    arms_out: dict[str, Any] = {}
    for arm_idx, arm in enumerate(zcfg["causal_arms"]):
        proc_ctx = z1p.preprocess_arm(raw_ctx, arm, fit_stop, dt_s=zcfg["dt_s"])
        causality = _verify_causality_five_methods(
            raw_ctx,
            fit_stop,
            int(zcfg["causality_cut"]),
            l_past=int(zcfg["l_past"]),
            h_fut=int(zcfg["h_fut"]),
            d=int(zcfg["dimensions"][0]),
            model_cfg=mcfg,
            causal_arm=arm,
            dt_s=zcfg["dt_s"],
        )
        ws = ps.prepare_subspace_workspace(
            proc_ctx[:fit_stop],
            l_past=int(zcfg["l_past"]),
            h_fut=int(zcfg["h_fut"]),
            ridge=mcfg["ridge"],
            scale_floor=mcfg["scale_floor"],
            max_d=max(zcfg["dimensions"]),
        )
        # Check non-causal signal sensitivity for PCA vs RRR/CCA/SSI at post-fit prefix
        methods_out: dict[str, Any] = {}
        for m_idx, method in enumerate(proto["methods"]):
            dims_out: dict[str, Any] = {}
            for d in zcfg["dimensions"]:
                enc = ps.fit_subspace_encoder(
                    proc_ctx[:fit_stop],
                    method,
                    int(d),
                    l_past=int(zcfg["l_past"]),
                    h_fut=int(zcfg["h_fut"]),
                    workspace=ws,
                )
                ssm = ps.fit_latent_ssm(
                    enc,
                    proc_ctx[:fit_stop],
                    probe_fit,
                    var_ridge=mcfg["var_ridge"],
                    spectral_cap=mcfg["spectral_cap"],
                    noise_floor=mcfg["noise_floor"],
                )
                z_all = enc.transform(proc_ctx)
                # Sequential causal Kalman filter starting cleanly from post-fit boundary (3780..7560)
                zf_post, pf_post = ps.filter_context(ssm, proc_ctx[embargo_start:])

                oracle_rows, point_rows, kfp_rows, kfpost_rows = [], [], [], []
                early_pt, early_kfp, early_kfpost = [], [], []
                det_sq = {str(h): [] for h in horizons}
                kf_det_sq = {str(h): [] for h in horizons}
                oracle_det_sq = []

                for w_i, o in enumerate(origins):
                    target, ref_stat = truths[w_i]
                    rel_o = int(o) - embargo_start
                    z0_enc = z_all[o]
                    z0_kf = zf_post[rel_o]
                    p0_kf = pf_post[rel_o]

                    # Deterministic forecast from encoder point & KF point
                    f_enc = ps.deterministic_forecast_paths(ssm, z0_enc, frames)
                    f_kf = ps.deterministic_forecast_paths(ssm, z0_kf, frames)
                    z_fut = z_all[o + 1:o + 1 + frames]
                    f_ora = z_fut @ ssm.H_probe.T
                    oracle_det_sq.append(float(np.mean((f_ora - target) ** 2)))
                    for h in horizons:
                        det_sq[str(h)].append(float(np.mean((f_enc[:h] - target[:h]) ** 2)))
                        kf_det_sq[str(h)].append(float(np.mean((f_kf[:h] - target[:h]) ** 2)))

                    # Paired stochastic draws sharing exact SeedSequence across methods/initializations
                    def _rng(regime_tag: int) -> np.random.Generator:
                        return np.random.default_rng(
                            np.random.SeedSequence([mcfg["seed"], fish_idx, arm_idx, int(d), int(o), regime_tag])
                        )

                    s_ora = ps.obs_oracle_paths(ssm, z_fut, draws, _rng(1))
                    s_pt = ps.rollout_paths(ssm, z0_enc, frames, draws, _rng(2), P_init=None)
                    s_kfp = ps.rollout_paths(ssm, z0_kf, frames, draws, _rng(2), P_init=None)
                    s_kfpost = ps.rollout_paths(ssm, z0_kf, frames, draws, _rng(2), P_init=p0_kf)

                    oracle_rows.append(_window_energy_metrics(s_ora, target, ref_stat, scoring))
                    point_rows.append(_window_energy_metrics(s_pt, target, ref_stat, scoring))
                    kfp_rows.append(_window_energy_metrics(s_kfp, target, ref_stat, scoring))
                    kfpost_rows.append(_window_energy_metrics(s_kfpost, target, ref_stat, scoring))

                    early_pt.append(_early_metrics(s_pt, target, early, scoring))
                    early_kfp.append(_early_metrics(s_kfp, target, early, scoring))
                    early_kfpost.append(_early_metrics(s_kfpost, target, early, scoring))

                def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
                    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

                dims_out[str(d)] = {
                    "spectral_radius": ssm.spectral_radius,
                    "p_inf_trace_mean": float(np.trace(ssm.P_inf) / d),
                    "g31_obs_oracle": {
                        "det_mse": float(np.mean(oracle_det_sq)),
                        "rollout": _mean_dict(oracle_rows),
                    },
                    "deterministic_forecast_mse": {
                        "encoder_point": {k: float(np.mean(v)) for k, v in det_sq.items()},
                        "kf_point": {k: float(np.mean(v)) for k, v in kf_det_sq.items()},
                    },
                    "rollout_point_init": {**_mean_dict(point_rows), **_mean_dict(early_pt)},
                    "rollout_kf_point_init": {**_mean_dict(kfp_rows), **_mean_dict(early_kfp)},
                    "rollout_g32_kf_posterior_init": {**_mean_dict(kfpost_rows), **_mean_dict(early_kfpost)},
                }
            methods_out[method] = dims_out
        arms_out[arm] = {
            "causality_audit": causality,
            "methods": methods_out,
        }
        print(
            f"[R1+G3 zf {fish_id}] {arm}: done (pca64 ora={methods_out['pca']['64']['g31_obs_oracle']['rollout']['path_es']:.4f}, "
            f"rrr64 ora={methods_out['rrr']['64']['g31_obs_oracle']['rollout']['path_es']:.4f}, "
            f"rrr64 mse27={methods_out['rrr']['64']['deterministic_forecast_mse']['encoder_point']['27']:.4f})",
            flush=True,
        )

    return {
        **provenance,
        "origins": origins.tolist(),
        "pg2_d_slow_fast_64_obs_oracle_path_es": pg2_d_oracle,
        "arms": arms_out,
    }


def _runtime_bpod_receipt(spec: dict, materials: dict, offline) -> tuple[dict, dict]:
    """Recheck a pinned Bpod fit without requiring the archive's BLAS bit pattern."""
    record = spec["v3_record"]
    archived = record["bpod"]
    files = {}
    for slot in ("trial", "bpod"):
        pin = record["sidecars"][slot]
        files[slot] = offline.fetch(pin["url"], pin["bytes"], size=pin["bytes"],
                                    etag=pin["listed_etag"], sha256=pin["sha256"])
    base = materials["m0_protocol"]
    observed = intake.m0._bpod_alignment(
        intake.m0._read_trials(files["trial"])["intervals_0"],
        np.load(files["bpod"], allow_pickle=False),
        base["clock_gate"],
    )
    # Centered clock arithmetic spans thousands of seconds. These absolute tolerances
    # cover floating-point reduction differences only, not a change in admission.
    tolerances = {"bpod_rate": 1e-14, "bpod_p95_s": 1e-10}
    _require(observed["bpod_pass"] is archived["bpod_pass"] is True
             and observed["bpod_rows"] == archived["bpod_rows"]
             and all(math.isclose(observed[k], archived[k], rel_tol=0.0, abs_tol=tol)
                     for k, tol in tolerances.items()),
             f"IBL Bpod receipt differs beyond rounding for {spec['subject']}")
    witness = {"archived": archived, "observed": observed, "abs_tolerance": tolerances}
    # Only the two derived scalars can change. Legacy admit still verifies sidecars,
    # anchor spans, coverage, clocks and archived spike-range receipts itself.
    return {**spec, "v3_record": {**record, "bpod": observed}}, witness


class _CachedBoundRanges(m3abc.BoundRanges):
    """Spool only complete SHA-pinned ranges; don't expose truncated bodies to Parquet."""

    def __init__(self, root, bucket, receipts, timeout):
        super().__init__(root, bucket, receipts, timeout)
        self.by_header = {(url, f"bytes={lo}-{hi - 1}"): (url, (lo, hi))
                          for url, (lo, hi) in self.expected}
        self.wire_bytes = 0

    def _fill(self, key, request, path, expected):
        size = expected["bytes"]
        with TemporaryDirectory(dir=self.root, prefix=".range-") as temp:
            partial = Path(temp) / "range"
            for attempt in (1, 2):
                remaining = size
                digest = hashlib.sha256()
                with super()._open(request) as response, partial.open("wb") as out:
                    while remaining:
                        try:
                            chunk = response.read(min(1 << 20, remaining))
                        except (IncompleteRead, ConnectionResetError, SSLEOFError, TimeoutError) as exc:
                            self.wire_bytes += len(getattr(exc, "partial", b""))
                            break
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        self.wire_bytes += len(chunk)
                        remaining -= len(chunk)
                if not remaining:
                    m3abc._need(digest.hexdigest() == expected["sha256"], "IBL range digest changed")
                    partial.replace(path)
                    return
                m3abc._need(attempt == 1, f"Truncated pinned IBL {expected['purpose']} range after exact replay")
                self.requested.remove(key)

    @contextmanager
    def _open(self, request):
        headers = {k.lower(): v for k, v in request.header_items()}
        key = self.by_header.get((request.full_url, headers.get("range")))
        expected = self.expected.get(key)
        m3abc._need(expected is not None and key not in self.requested and request.get_method() == "GET"
                    and headers.get("if-match") == expected["listed_etag"]
                    and headers.get("accept-encoding") == "identity", "Unregistered or repeated IBL cache range")
        path = self.root / expected["sha256"]
        m3abc._need(not path.is_symlink(), "Symlink in verified IBL range cache")
        if not path.exists():
            self._fill(key, request, path, expected)
        else:
            self.requested.add(key)
        size = expected["bytes"]
        lo, hi = key[1]
        with path.open("rb") as body:
            m3abc._need(path.stat().st_size == size, "IBL range cache length changed")
            yield SimpleNamespace(
                status=206, geturl=lambda: key[0], read=body.read,
                headers={"Content-Length": str(size), "ETag": expected["listed_etag"],
                         "Content-Range": f"bytes {lo}-{hi - 1}/{expected['object_bytes']}"},
            )


def _load_ibl_dev_cohort(proto: dict, m3_proto: dict, cache_root: Path) -> tuple[list[dict], list[dict], dict]:
    refs, pins = m3abc.frozen_references(m3_proto)
    materials = intake._load_materials(cache_root / "ibl-m0-v1", cache_root / "ibl-m2-loao-v3")
    specs = intake.build_specs(materials)
    _require([s["subject"] for s in specs] == proto["ibl"]["cohort"], "IBL dev cohort order mismatch")
    bounds = m3_proto["transport"]

    animals: dict[str, dict] = {}
    # All lazy pyarrow/replay imports used inside intake.admit are already warm:
    # pyarrow modules are imported at module top (process start), and
    # m2_ibl_v3_replay is warmed below so no worker thread performs a
    # first-time import while others hold the import lock.
    from . import m2_ibl_v3_replay as _replay_warm  # noqa: F401


    with ThreadPoolExecutor(max_workers=3) as pool:
        def _fetch_one(spec):
            ref = refs[spec["subject"]]
            transport = _CachedBoundRanges(
                cache_root / "ibl-r1-verified-ranges",
                materials["m0_protocol"]["sources"]["bucket"],
                ref["transport"]["ranges"],
                bounds["socket_timeout_s"],
            )
            offline = m3abc.src.PublicSources(
                materials[f"{spec['cache']}_cache"],
                materials["m0_protocol"]["sources"]["bucket"],
                {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": bounds["socket_timeout_s"]},
            )
            replay_spec = spec
            bpod_witness = None
            if spec["kind"] == "replay_v3":
                replay_spec, bpod_witness = _runtime_bpod_receipt(spec, materials, offline)
            admitted = intake.admit(replay_spec, materials, transport, {spec["cache"]: offline})
            _require(admitted["ok"], f"IBL admit failed for {spec['subject']}: {admitted.get('issue')}")
            transport.assert_complete()
            _require(offline.request_count == 0, "Offline cache requested remote GETs")
            return spec["subject"], {
                "spec": spec,
                "admitted": admitted,
                "bpod_witness": bpod_witness,
                "transport": {"GETs": transport.request_count, "bytes": transport.bytes_received,
                              "wire_bytes": transport.wire_bytes},
            }

        futs = [pool.submit(_fetch_one, s) for s in specs]
        for f in as_completed(futs):
            subj, payload = f.result()
            animals[subj] = payload

    ordered = [animals[s] for s in proto["ibl"]["cohort"]]
    totals = {
        "GETs": sum(a["transport"]["GETs"] for a in ordered),
        "bytes": sum(a["transport"]["bytes"] for a in ordered),
        "wire_bytes": sum(a["transport"]["wire_bytes"] for a in ordered),
        "bpod_replay": {a["spec"]["subject"]: a["bpod_witness"] for a in ordered
                        if a["bpod_witness"] is not None},
    }
    return specs, ordered, totals


def _run_ibl_mouse(mouse_idx: int, spec: dict, admitted: dict, proto: dict) -> dict[str, Any]:
    icfg = proto["ibl"]
    mcfg = proto["model"]
    bin_ms = int(icfg["bin_ms"])
    dt_s = float(icfg["dt_s"])
    ids = m3neural._panel_ids(spec)
    phases = admitted["phases"]
    windows = spec["windows"]
    _require(int(windows[1][1]) == int(windows[2][0]), "Expected calibration immediately adjacent to evaluation")

    unit_phases, reg_phases = [], []
    for phase, win in zip(phases, windows, strict=True):
        edges = m3abc.legacy._phase_edges(win[0], win[1], bin_ms)
        u_counts = m3abc.legacy._unit_counts(
            np.asarray(phase["times"], dtype=np.float64),
            np.asarray(phase["clusters"]),
            ids,
            edges,
        )
        r_counts = m3abc.legacy._region_counts(u_counts)
        unit_phases.append(u_counts.astype(np.float64) / dt_s)  # (720, 40) in Hz
        reg_phases.append(r_counts.astype(np.float64) / (dt_s * icfg["units_per_region"]))  # (720, 2) in Hz/unit

    x_fit = unit_phases[0]                  # (720, 40)
    y_reg_fit = reg_phases[0]               # (720, 2)
    x_post = np.vstack((unit_phases[1], unit_phases[2]))    # (1440, 40) cal+eval adjacent
    y_reg_post = np.vstack((reg_phases[1], reg_phases[2]))  # (1440, 2)

    # Fit standardization on probe outputs for scale-matched path_es & scoring
    reg_mean = y_reg_fit.mean(axis=0)
    reg_sd = np.maximum(y_reg_fit.std(axis=0), mcfg["scale_floor"])
    unit_mean = x_fit.mean(axis=0)
    unit_sd = np.maximum(x_fit.std(axis=0), mcfg["scale_floor"])

    y_reg_fit_std = (y_reg_fit - reg_mean) / reg_sd
    y_reg_post_std = (y_reg_post - reg_mean) / reg_sd
    y_unit_fit_std = (x_fit - unit_mean) / unit_sd
    y_unit_post_std = (x_post - unit_mean) / unit_sd

    # Fit-standardized targets + physical targets inside evaluation block [720..1440)
    eval_lo = len(unit_phases[1])  # 720
    max_h = max(int(h) for h in icfg["forecast_horizons_bins"])
    stride = int(icfg["stride_bins"])
    grid = np.arange(eval_lo, len(x_post) - max_h, stride, dtype=np.int64)
    if len(grid) > int(icfg["max_origins"]):
        grid = grid[np.linspace(0, len(grid) - 1, int(icfg["max_origins"]), dtype=int)]

    rollout_bins = int(icfg["rollout_bins"])
    early_bins = int(icfg["early_bins"])
    draws = int(icfg["draws"])
    horizons = [int(h) for h in icfg["forecast_horizons_bins"]]
    ibl_scoring = {
        "lags_frames": [1, 4, 8],
        "spatial_probe_prefix": 2,
        "psd_probe_prefix": 2,
        "diagnostic_tail_fit_sd": 5.0,
        "epsilon_variance": 1e-12,
    }

    # Prefix causality check across all 5 methods on (x_fit, x_post)
    cut_total = len(x_fit) + int(icfg["causality_cut_eval_bin"])
    causality = _verify_causality_five_methods(
        np.vstack((x_fit, x_post)),
        len(x_fit),
        cut_total,
        l_past=int(icfg["l_past"]),
        h_fut=int(icfg["h_fut"]),
        d=4,
        model_cfg=mcfg,
        causal_arm=None,
        dt_s=dt_s,
    )

    all_dims = list(icfg["instantaneous_dimensions"]) + list(icfg["delay_only_dimensions"])
    ws = ps.prepare_subspace_workspace(
        x_fit,
        l_past=int(icfg["l_past"]),
        h_fut=int(icfg["h_fut"]),
        ridge=mcfg["ridge"],
        scale_floor=mcfg["scale_floor"],
        max_d=max(all_dims),
    )

    methods_out: dict[str, Any] = {}
    for method in proto["methods"]:
        dims = icfg["instantaneous_dimensions"] if method == "pca" else all_dims
        dims_out: dict[str, Any] = {}
        for d in dims:
            enc = ps.fit_subspace_encoder(
                x_fit,
                method,
                int(d),
                l_past=int(icfg["l_past"]),
                h_fut=int(icfg["h_fut"]),
                workspace=ws,
            )
            # Fit SSM reading out standardized 2-region rates (primary) and 40-unit rates (secondary)
            ssm_reg = ps.fit_latent_ssm(
                enc, x_fit, y_reg_fit_std, var_ridge=mcfg["var_ridge"], spectral_cap=mcfg["spectral_cap"], noise_floor=mcfg["noise_floor"]
            )
            # Separate H_probe for 40-unit physical MSE evaluation on the exact same latent sequence Z_tr
            z_tr = enc.transform(x_fit)
            cov_z = (z_tr.T @ z_tr) / len(z_tr)
            lam_u = max(1e-8, 1e-6 * float(np.trace(cov_z)) / max(1, int(d)))
            H_unit_std = np.linalg.solve(cov_z + lam_u * np.eye(int(d)), (z_tr.T @ y_unit_fit_std) / len(z_tr)).T

            z_post = enc.transform(x_post)
            zf_post, pf_post = ps.filter_context(ssm_reg, x_post)

            reg_mse_enc = {str(h): [] for h in horizons}
            reg_mse_kf = {str(h): [] for h in horizons}
            unit_mse_enc = {str(h): [] for h in horizons}
            reg_oracle_mse = []
            ora_es, pt_es, kfp_es, kfpost_es = [], [], [], []
            early_pt_es, early_kfp_es, early_kfpost_es = [], [], []

            for o in grid:
                oi = int(o)
                z0_enc = z_post[oi]
                z0_kf = zf_post[oi]
                p0_kf = pf_post[oi]

                f_std_enc = ps.deterministic_forecast_paths(ssm_reg, z0_enc, max_h)
                f_std_kf = ps.deterministic_forecast_paths(ssm_reg, z0_kf, max_h)
                # Map standardized predictions back to physical (Hz/unit) for matched MSE
                f_phys_enc = f_std_enc * reg_sd + reg_mean
                f_phys_kf = f_std_kf * reg_sd + reg_mean
                tr_phys_reg = y_reg_post[oi + 1:oi + 1 + max_h]

                z_fut = z_post[oi + 1:oi + 1 + max_h]
                ora_phys_reg = (z_fut @ ssm_reg.H_probe.T) * reg_sd + reg_mean
                reg_oracle_mse.append(float(np.mean((ora_phys_reg - tr_phys_reg) ** 2)))

                # Secondary 40-unit physical forecast MSE from encoder latent propagation
                z_roll_enc = np.empty((max_h, int(d)), dtype=np.float64)
                st = z0_enc.copy()
                for t_s in range(max_h):
                    st = ssm_reg.A @ st
                    z_roll_enc[t_s] = st
                u_phys_enc = (z_roll_enc @ H_unit_std.T) * unit_sd + unit_mean
                tr_phys_u = x_post[oi + 1:oi + 1 + max_h]

                for h in horizons:
                    reg_mse_enc[str(h)].append(float(np.mean((f_phys_enc[:h] - tr_phys_reg[:h]) ** 2)))
                    reg_mse_kf[str(h)].append(float(np.mean((f_phys_kf[:h] - tr_phys_reg[:h]) ** 2)))
                    unit_mse_enc[str(h)].append(float(np.mean((u_phys_enc[:h] - tr_phys_u[:h]) ** 2)))

                tr_std_roll = y_reg_post_std[oi + 1:oi + 1 + rollout_bins]
                ref_stat = pg2._path_statistics(tr_std_roll[None, :, :], ibl_scoring)

                def _rng(tag: int) -> np.random.Generator:
                    return np.random.default_rng(np.random.SeedSequence([mcfg["seed"] + 50, mouse_idx, int(d), oi, tag]))

                s_ora = ps.obs_oracle_paths(ssm_reg, z_fut[:rollout_bins], draws, _rng(1))
                s_pt = ps.rollout_paths(ssm_reg, z0_enc, rollout_bins, draws, _rng(2), P_init=None)
                s_kfp = ps.rollout_paths(ssm_reg, z0_kf, rollout_bins, draws, _rng(2), P_init=None)
                s_kfpost = ps.rollout_paths(ssm_reg, z0_kf, rollout_bins, draws, _rng(2), P_init=p0_kf)

                ora_es.append(_window_energy_metrics(s_ora, tr_std_roll, ref_stat, ibl_scoring)["path_es"])
                pt_es.append(_window_energy_metrics(s_pt, tr_std_roll, ref_stat, ibl_scoring)["path_es"])
                kfp_es.append(_window_energy_metrics(s_kfp, tr_std_roll, ref_stat, ibl_scoring)["path_es"])
                kfpost_es.append(_window_energy_metrics(s_kfpost, tr_std_roll, ref_stat, ibl_scoring)["path_es"])

                early_pt_es.append(_early_metrics(s_pt, tr_std_roll, early_bins, ibl_scoring)["early_path_es"])
                early_kfp_es.append(_early_metrics(s_kfp, tr_std_roll, early_bins, ibl_scoring)["early_path_es"])
                early_kfpost_es.append(_early_metrics(s_kfpost, tr_std_roll, early_bins, ibl_scoring)["early_path_es"])

            dims_out[str(d)] = {
                "spectral_radius": ssm_reg.spectral_radius,
                "g31_obs_oracle_region_phys_mse": float(np.mean(reg_oracle_mse)),
                "g31_obs_oracle_rollout_path_es": float(np.mean(ora_es)),
                "region_phys_mse_enc": {k: float(np.mean(v)) for k, v in reg_mse_enc.items()},
                "region_phys_mse_kf": {k: float(np.mean(v)) for k, v in reg_mse_kf.items()},
                "unit40_phys_mse_enc": {k: float(np.mean(v)) for k, v in unit_mse_enc.items()},
                "rollout_5s_path_es": {
                    "point_init": float(np.mean(pt_es)),
                    "kf_point_init": float(np.mean(kfp_es)),
                    "g32_kf_posterior_init": float(np.mean(kfpost_es)),
                },
                "rollout_1s_early_path_es": {
                    "point_init": float(np.mean(early_pt_es)),
                    "kf_point_init": float(np.mean(early_kfp_es)),
                    "g32_kf_posterior_init": float(np.mean(early_kfpost_es)),
                },
            }
        methods_out[method] = dims_out

    print(
        f"[R1+G3 ibl {spec['subject']}] done (pca40 m20={methods_out['pca']['40']['region_phys_mse_enc']['20']:.3f}, "
        f"rrr40 m20={methods_out['rrr']['40']['region_phys_mse_enc']['20']:.3f}, "
        f"cca16 m20={methods_out['cca']['16']['region_phys_mse_enc']['20']:.3f})",
        flush=True,
    )
    return {
        "subject": spec["subject"],
        "n_eval_origins": int(len(grid)),
        "causality_audit": causality,
        "methods": methods_out,
    }


def _summarize_and_gate(zf_fish: dict[str, dict], ibl_mice: list[dict], proto: dict) -> dict[str, Any]:
    zcfg = proto["zebrafish"]
    icfg = proto["ibl"]
    gates = proto["wave2_gates"]

    # Zebrafish equal-fish averages + G3.1 floor reduction vs PG2-D 64-slot OBS-oracle
    zf_summary: dict[str, Any] = {}
    pg2_d_base_mean = float(np.mean([zf_fish[fid]["pg2_d_slow_fast_64_obs_oracle_path_es"] for fid in zcfg["fish"]]))
    for arm in zcfg["causal_arms"]:
        arm_sum: dict[str, Any] = {}
        for method in proto["methods"]:
            m_sum: dict[str, Any] = {}
            for d in zcfg["dimensions"]:
                ds = str(d)
                rows = [zf_fish[fid]["arms"][arm]["methods"][method][ds] for fid in zcfg["fish"]]
                ora_es = float(np.mean([r["g31_obs_oracle"]["rollout"]["path_es"] for r in rows]))
                pt_es = float(np.mean([r["rollout_point_init"]["path_es"] for r in rows]))
                kfp_es = float(np.mean([r["rollout_kf_point_init"]["path_es"] for r in rows]))
                kfpost_es = float(np.mean([r["rollout_g32_kf_posterior_init"]["path_es"] for r in rows]))
                early_kfp = float(np.mean([r["rollout_kf_point_init"]["early_path_es"] for r in rows]))
                early_kfpost = float(np.mean([r["rollout_g32_kf_posterior_init"]["early_path_es"] for r in rows]))
                mse27 = float(np.mean([r["deterministic_forecast_mse"]["encoder_point"]["27"] for r in rows]))
                m_sum[ds] = {
                    "obs_oracle_path_es": ora_es,
                    "obs_oracle_floor_drop_vs_pg2d_pct": float(100.0 * (1.0 - ora_es / pg2_d_base_mean)),
                    "point_path_es": pt_es,
                    "kf_point_path_es": kfp_es,
                    "g32_kf_posterior_path_es": kfpost_es,
                    "early10_kf_point_path_es": early_kfp,
                    "early10_g32_kf_posterior_path_es": early_kfpost,
                    "g32_early_delta_pct": float(100.0 * (1.0 - early_kfpost / max(early_kfp, 1e-12))),
                    "forecast_mse_h27": mse27,
                    "per_fish": {
                        fid: {
                            "obs_oracle_path_es": float(zf_fish[fid]["arms"][arm]["methods"][method][ds]["g31_obs_oracle"]["rollout"]["path_es"]),
                            "point_path_es": float(zf_fish[fid]["arms"][arm]["methods"][method][ds]["rollout_point_init"]["path_es"]),
                            "kf_point_path_es": float(zf_fish[fid]["arms"][arm]["methods"][method][ds]["rollout_kf_point_init"]["path_es"]),
                            "g32_kf_posterior_path_es": float(zf_fish[fid]["arms"][arm]["methods"][method][ds]["rollout_g32_kf_posterior_init"]["path_es"]),
                            "forecast_mse_h27": float(zf_fish[fid]["arms"][arm]["methods"][method][ds]["deterministic_forecast_mse"]["encoder_point"]["27"]),
                        }
                        for fid in zcfg["fish"]
                    },
                }
            arm_sum[method] = m_sum
        zf_summary[arm] = arm_sum

    # IBL 6-mouse equal-weight averages & paired win counts vs same-d PCA
    ibl_summary: dict[str, Any] = {}
    all_dims = list(icfg["instantaneous_dimensions"]) + list(icfg["delay_only_dimensions"])
    for method in proto["methods"]:
        m_sum = {}
        dims = icfg["instantaneous_dimensions"] if method == "pca" else all_dims
        for d in dims:
            ds = str(d)
            rows = [m["methods"][method][ds] for m in ibl_mice]
            # Compare vs same-d PCA when d <= 40, else vs PCA at d=40
            ref_d = ds if int(d) <= 40 else "40"
            pca_rows = [m["methods"]["pca"][ref_d] for m in ibl_mice]
            mse20_wins = sum(int(r["region_phys_mse_enc"]["20"] < p["region_phys_mse_enc"]["20"]) for r, p in zip(rows, pca_rows, strict=True))
            mse4_wins = sum(int(r["region_phys_mse_enc"]["4"] < p["region_phys_mse_enc"]["4"]) for r, p in zip(rows, pca_rows, strict=True))
            m_sum[ds] = {
                "obs_oracle_region_mse": float(np.mean([r["g31_obs_oracle_region_phys_mse"] for r in rows])),
                "obs_oracle_rollout_path_es": float(np.mean([r["g31_obs_oracle_rollout_path_es"] for r in rows])),
                "region_mse_h4_1s": float(np.mean([r["region_phys_mse_enc"]["4"] for r in rows])),
                "region_mse_h20_5s": float(np.mean([r["region_phys_mse_enc"]["20"] for r in rows])),
                "unit40_mse_h20_5s": float(np.mean([r["unit40_phys_mse_enc"]["20"] for r in rows])),
                "rollout_5s_point_path_es": float(np.mean([r["rollout_5s_path_es"]["point_init"] for r in rows])),
                "rollout_5s_kf_point_path_es": float(np.mean([r["rollout_5s_path_es"]["kf_point_init"] for r in rows])),
                "rollout_5s_g32_posterior_path_es": float(np.mean([r["rollout_5s_path_es"]["g32_kf_posterior_init"] for r in rows])),
                "early1s_kf_point_path_es": float(np.mean([r["rollout_1s_early_path_es"]["kf_point_init"] for r in rows])),
                "early1s_g32_posterior_path_es": float(np.mean([r["rollout_1s_early_path_es"]["g32_kf_posterior_init"] for r in rows])),
                "wins_vs_pca_mse_h4_1s": mse4_wins,
                "wins_vs_pca_mse_h20_5s": mse20_wins,
            }
        ibl_summary[method] = m_sum

    # Wave-2 Gate Check on primary arm (raw_slow_drift on zebrafish) & IBL 6 mice
    best_floor_drop_frac = max(
        1.0 - (zf_summary["raw_slow_drift"][m][str(d)]["obs_oracle_path_es"] / pg2_d_base_mean)
        for m in proto["methods"]
        for d in zcfg["dimensions"]
    )
    floor_pass = bool(best_floor_drop_frac >= gates["obs_oracle_floor_drop_fraction"])

    pred_methods = [m for m in proto["methods"] if m != "pca"]
    zf_pred_winners: list[dict] = []
    for m in pred_methods:
        for d in zcfg["dimensions"]:
            ds = str(d)
            p_pca = zf_summary["raw_slow_drift"]["pca"][ds]["per_fish"]
            p_new = zf_summary["raw_slow_drift"][m][ds]["per_fish"]
            min_es_gain = min(1.0 - p_new[f]["point_path_es"] / p_pca[f]["point_path_es"] for f in zcfg["fish"])
            min_mse_gain = min(1.0 - p_new[f]["forecast_mse_h27"] / p_pca[f]["forecast_mse_h27"] for f in zcfg["fish"])
            if min_es_gain >= gates["zebrafish_min_path_es_and_mse_gain_fraction"] and min_mse_gain >= gates["zebrafish_min_path_es_and_mse_gain_fraction"]:
                zf_pred_winners.append({"method": m, "d": d, "min_es_gain": min_es_gain, "min_mse_gain": min_mse_gain})

    ibl_pred_winners = [
        {"method": m, "d": d, "wins_5s": ibl_summary[m][str(d)]["wins_vs_pca_mse_h20_5s"], "wins_1s": ibl_summary[m][str(d)]["wins_vs_pca_mse_h4_1s"]}
        for m in pred_methods
        for d in all_dims
        if ibl_summary[m][str(d)]["wins_vs_pca_mse_h20_5s"] >= gates["ibl_min_mouse_wins_out_of_6"]
        or ibl_summary[m][str(d)]["wins_vs_pca_mse_h4_1s"] >= gates["ibl_min_mouse_wins_out_of_6"]
    ]

    trigger_pg2e = bool(floor_pass and len(zf_pred_winners) > 0 and len(ibl_pred_winners) > 0)
    return {
        "pg2_d_64_obs_oracle_mean_path_es": pg2_d_base_mean,
        "zebrafish": zf_summary,
        "ibl": ibl_summary,
        "wave2_gate": {
            "best_obs_oracle_floor_drop_fraction": best_floor_drop_frac,
            "obs_oracle_floor_controllable": floor_pass,
            "zebrafish_predictive_beats_pca": zf_pred_winners,
            "ibl_predictive_beats_pca": ibl_pred_winners,
            "trigger_pg2_e_80_slots_and_g33": trigger_pg2e,
            "recommendation": (
                "TRIGGER_PG2E_80_AND_G33"
                if trigger_pg2e
                else "PIVOT_TO_NONLINEAR_OR_SWITCHING_SSM_NO_MORE_LINEAR_SLOTS"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cache = Path.home() / "Library/Caches/magi-hg"
    parser.add_argument("--ibl-cache", type=Path, default=cache)
    args = parser.parse_args()

    proto = contract.pinned_json(PROTOCOL)
    pg1_p, pg2_p, _, pg2_d, m3_p = _check_frozen_parents(proto)
    out_path = contract.ROOT / proto["artifacts"]["result"]
    _require(not out_path.exists() and not out_path.is_symlink(), f"Refusing overwrite: {out_path}")

    started = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    _, ibl_loaded, ibl_transport = _load_ibl_dev_cohort(proto, m3_p, args.ibl_cache)
    print(f"[R1+G3 IBL] admitted {len(ibl_loaded)} frozen panels: {ibl_transport}", flush=True)
    zf_fish = {
        fid: _run_zebrafish_fish(idx, fid, proto, pg1_p, pg2_p, pg2_d)
        for idx, fid in enumerate(proto["zebrafish"]["fish"])
    }
    ibl_mice = [
        _run_ibl_mouse(idx, item["spec"], item["admitted"], proto)
        for idx, item in enumerate(ibl_loaded)
    ]

    summary = _summarize_and_gate(zf_fish, ibl_mice, proto)
    code_files = (
        Path(ps.__file__).resolve(),
        Path(__file__).resolve(),
    )
    report = {
        "schema": SCHEMA,
        "protocol": PROTOCOL,
        "started_at_utc": started,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "runtime": {
            "python": platform.python_version(),
            **{pkg: version(pkg) for pkg in ("numpy", "scipy", "pyarrow", "h5py", "hdf5plugin")},
        },
        "code_sha256": {str(p.relative_to(contract.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
        "zebrafish": zf_fish,
        "ibl": {"transport": ibl_transport, "animals": ibl_mice},
        "summary": summary,
        "promotion": "none",
    }
    _assert_all_finite(report)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with out_path.open("x", encoding="utf-8") as fh:
        fh.write(encoded)
    print(f"[R1+G3] wrote {out_path} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
