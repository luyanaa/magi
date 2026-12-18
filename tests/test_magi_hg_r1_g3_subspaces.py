"""Unit tests for Wave 1 R1 + G3.1/G3.2 predictive subspaces and posterior init."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from decoder import predictive_subspaces as ps
from experiments.magi_hg_round import r1_g3_study as study


def _make_distractor_ssm_series(t_len: int = 2400, seed: int = 20261777) -> tuple[np.ndarray, np.ndarray]:
    """Predictable 4D dynamics masked at lag-0 by zero-memory correlated distractor noise."""
    rng = np.random.default_rng(seed)
    theta1, theta2 = 0.25, 0.12
    a_true = np.zeros((4, 4))
    a_true[0:2, 0:2] = 0.94 * np.array([[np.cos(theta1), -np.sin(theta1)], [np.sin(theta1), np.cos(theta1)]])
    a_true[2:4, 2:4] = 0.90 * np.array([[np.cos(theta2), -np.sin(theta2)], [np.sin(theta2), np.cos(theta2)]])
    c_dyn = rng.normal(0.0, 0.55, size=(32, 4))
    # 6 shared instantaneous (i.i.d. across t) distractor modes with huge lag-0 shared covariance
    c_dist = rng.normal(0.0, 1.8, size=(32, 6))
    c_probe = rng.normal(0.0, 0.80, size=(8, 4))

    x = np.zeros((t_len, 32))
    y = np.zeros((t_len, 8))
    cur = np.zeros(4)
    for t in range(t_len):
        cur = a_true @ cur + rng.normal(0.0, 0.5, size=4)
        dist = rng.normal(0.0, 1.0, size=6)
        x[t] = c_dyn @ cur + c_dist @ dist + rng.normal(0.0, 0.25, size=32)
        y[t] = c_probe @ cur + rng.normal(0.0, 0.15, size=8)
    return x, y


def test_predictive_methods_outperform_pca_on_distractor_ssm() -> None:
    x, y = _make_distractor_ssm_series(t_len=2400)
    fit_stop = 1400
    x_tr, y_tr = x[:fit_stop], y[:fit_stop]
    x_ev, y_ev = x[fit_stop:], y[fit_stop:]

    ws = ps.prepare_subspace_workspace(x_tr, l_past=4, h_fut=4, ridge=1e-2, max_d=4)
    origins = np.arange(40, len(x_ev) - 12, 16)
    h_steps = 8

    mses: dict[str, float] = {}
    for method in ps.METHODS:
        enc = ps.fit_subspace_encoder(x_tr, method, 4, l_past=4, h_fut=4, workspace=ws)
        ssm = ps.fit_latent_ssm(enc, x_tr, y_tr, var_ridge=1e-2, spectral_cap=0.995)
        z_ev = enc.transform(x_ev)
        sq = []
        for o in origins:
            pred = ps.deterministic_forecast_paths(ssm, z_ev[o], h_steps)
            sq.append(float(np.mean((pred - y_ev[o + 1:o + 1 + h_steps]) ** 2)))
        mses[method] = float(np.mean(sq))

    for pred_m in ("rrr", "cca", "subspace_id"):
        assert mses[pred_m] < mses["pca"] * 0.70, f"{pred_m}={mses[pred_m]} failed to beat pca={mses['pca']}"


def test_prefix_invariance_all_five_encoders_and_kalman_filter() -> None:
    x, _ = _make_distractor_ssm_series(t_len=600, seed=20261788)
    fit_stop = 300
    cut = 420
    cfg = {"ridge": 1e-2, "var_ridge": 1e-2, "spectral_cap": 0.995, "noise_floor": 1e-4, "scale_floor": 1e-6}
    rep = study._verify_causality_five_methods(x, fit_stop, cut, l_past=4, h_fut=4, d=4, model_cfg=cfg)
    assert all(rep[m]["strictly_causal"] for m in ps.METHODS)

    # NaN poisoning strictly after cut must also leave <= cut completely unchanged for encode + KF
    pert_nan = x.copy()
    pert_nan[cut + 1:] = np.nan
    ws = ps.prepare_subspace_workspace(x[:fit_stop], l_past=4, h_fut=4, max_d=4)
    for m in ps.METHODS:
        enc = ps.fit_subspace_encoder(x[:fit_stop], m, 4, l_past=4, h_fut=4, workspace=ws)
        ssm = ps.fit_latent_ssm(enc, x[:fit_stop], x[:fit_stop, :4])
        z0 = enc.transform(x)[:cut + 1]
        z1 = enc.transform(pert_nan)[:cut + 1]
        assert np.max(np.abs(z0 - z1)) == 0.0
        f0, p0 = ps.filter_context(ssm, x[fit_stop:cut + 1])
        f1, p1 = ps.filter_context(ssm, pert_nan[fit_stop:cut + 1])
        assert np.max(np.abs(f0 - f1)) == 0.0 and np.max(np.abs(p0 - p1)) == 0.0


def test_g32_posterior_init_recovers_p0_covariance_and_determinism() -> None:
    enc = ps.SubspaceEncoder(
        method="pca",
        d=3,
        l_past=1,
        obs_mean=np.zeros(3),
        obs_std=np.ones(3),
        hankel_mean=np.zeros(3),
        weight=np.eye(3),
        bias=np.zeros(3),
    )
    ssm = ps.LatentSSM(
        encoder=enc,
        A=np.eye(3),
        Q=np.zeros((3, 3)),
        L_Q=np.zeros((3, 3)),
        C_ctx=np.eye(3),
        R_ctx=np.ones(3),
        J_info=np.eye(3),
        ctx_prec=np.eye(3),
        H_probe=np.eye(3),
        probe_sd=np.zeros(3),
        P_inf=np.eye(3),
        spectral_radius=1.0,
    )
    p0 = np.array([[0.8, 0.25, -0.1], [0.25, 0.5, 0.05], [-0.1, 0.05, 0.3]])
    z0 = np.array([1.5, -0.5, 0.2])

    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)
    draws1 = ps.rollout_paths(ssm, z0, frames=1, draws=4000, rng=rng1, P_init=p0)[:, 0, :]
    draws2 = ps.rollout_paths(ssm, z0, frames=1, draws=4000, rng=rng2, P_init=p0)[:, 0, :]
    np.testing.assert_array_equal(draws1, draws2)
    assert np.max(np.abs(draws1.mean(axis=0) - z0)) < 0.04
    assert np.max(np.abs(np.cov(draws1, rowvar=False) - p0)) < 0.05


def test_obs_oracle_ignores_probe_eval_and_main_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enc = ps.SubspaceEncoder("pca", 2, 1, np.zeros(4), np.ones(4), np.zeros(4), np.eye(4, 2), np.zeros(2))
    ssm = ps.LatentSSM(
        encoder=enc,
        A=0.8 * np.eye(2),
        Q=0.1 * np.eye(2),
        L_Q=np.sqrt(0.1) * np.eye(2),
        C_ctx=np.eye(4, 2),
        R_ctx=np.ones(4),
        J_info=np.eye(2),
        ctx_prec=np.eye(4, 2),
        H_probe=np.array([[1.0, 0.0], [0.0, 1.0]]),
        probe_sd=np.zeros(2),
        P_inf=0.1 * np.eye(2),
        spectral_radius=0.8,
    )
    ctx_eval = np.ones((10, 4))
    z_fut = enc.transform(ctx_eval)
    p_oracle = ps.obs_oracle_paths(ssm, z_fut, draws=4, rng=np.random.default_rng(1))
    assert p_oracle.shape == (4, 10, 2)

    existing = tmp_path / "r1_g3_v1_results.json"
    existing.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(study.contract, "pinned_json", lambda *_: {"artifacts": {"result": str(existing)}})
    monkeypatch.setattr(study, "_check_frozen_parents", lambda *_: ({}, {}, {}, {}, {}))
    monkeypatch.setattr(study.contract, "ROOT", Path("/"))
    with pytest.raises(ValueError, match="Refusing overwrite"):
        monkeypatch.setattr(sys, "argv", ["r1_g3_study.py"])
        study.main()


@pytest.mark.parametrize("error", [0.75, float("inf")])
def test_archive_serializes_versions_and_rejects_nonfinite_results(tmp_path, monkeypatch, error):
    out = tmp_path / "r1_g3_v1_results.json"
    cfg = {"artifacts": {"result": str(out)}, "zebrafish": {"fish": ["dev"]}}
    monkeypatch.setattr(sys, "argv", ["r1_g3_study.py"])
    monkeypatch.setattr(study.contract, "pinned_json", lambda *_: cfg)
    monkeypatch.setattr(study, "_check_frozen_parents", lambda *_: ({}, {}, {}, {}, {}))
    monkeypatch.setattr(study, "_load_ibl_dev_cohort", lambda *_: ([], [], {}))
    monkeypatch.setattr(study, "_run_zebrafish_fish", lambda *_: {"mse": error})
    monkeypatch.setattr(study, "_summarize_and_gate", lambda *_: {})
    if not np.isfinite(error):
        with pytest.raises(ValueError, match=r"Non-finite float at root\.zebrafish\.dev\.mse"):
            study.main()
        assert not out.exists()
        return
    study.main()
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["runtime"]["numpy"] == np.__version__
    assert record["zebrafish"]["dev"]["mse"] == error
    assert set(record["code_sha256"]) == {
        "decoder/predictive_subspaces.py", "experiments/magi_hg_round/r1_g3_study.py"
    }
