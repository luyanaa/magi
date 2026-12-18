"""Bit-exactness and integrity tests for z_param_store and the C2 bundle bridge."""
from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.magi_hg_round import z_param_store as zstore
from experiments.magi_hg_round import z_p0_c2_mismatch_selection_model as c2m


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_npz_roundtrip_bitwise(tmp_path):
    rng = _rng()
    arrays = {
        "fit__sens_b180_m12__a_c2": rng.normal(size=(5, 5)).astype(np.float64),
        "derived__sens_b180_m12__B0_d1_frozen_r__om_psd": rng.normal(size=(4, 4)),
        "scalar__sens_b180_m12__b": np.array(120.0, dtype=np.float64),
        "scalar__fish__n_anc": np.array(38, dtype=np.int64),
        "fit__sens_b180_m12__task_order": np.arange(38, dtype=np.int64),
        "data__fish__st_held": rng.normal(size=(11, 3)),
    }
    meta = {"name": "fish0", "f_idx": 0, "slices": {}}
    zstore.write_fish_bundle(tmp_path, 0, arrays, meta)
    loaded = zstore.load_fish_bundle(tmp_path, 0, verify=False)
    assert not zstore.diff_arrays(arrays, loaded["arrays"])
    assert loaded["meta"] == meta


def test_manifest_hash_verification(tmp_path):
    rng = _rng()
    arrays = {"data__fish__st_held": rng.normal(size=(2, 2))}
    zstore.write_fish_bundle(tmp_path, 0, arrays, {"name": "f", "f_idx": 0, "slices": {}})
    zstore.write_manifest(
        tmp_path,
        {"bundles": {"0": {"file": "bundle_f00.npz", "sha256": zstore.bundle_sha256(tmp_path, 0)}}},
    )
    loaded = zstore.load_fish_bundle(tmp_path, 0, verify=True)
    assert "data__fish__st_held" in loaded["arrays"]
    # Tamper: rewrite the npz with different bytes -> hash mismatch must raise.
    raw = bytearray((tmp_path / "bundle_f00.npz").read_bytes())
    raw[-1] ^= 0xFF
    (tmp_path / "bundle_f00.npz").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="hash mismatch"):
        zstore.load_fish_bundle(tmp_path, 0, verify=True)


def test_schema_guard(tmp_path):
    zstore.write_manifest(tmp_path, {"bundles": {}})
    zstore.load_manifest(tmp_path)  # schema injected by write_manifest
    bad = json.loads((tmp_path / "manifest.json").read_text())
    bad["schema"] = "magi_hg.param_store.v0"
    (tmp_path / "manifest.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="schema mismatch"):
        zstore.load_manifest(tmp_path)


def _fake_fitted_derived(rng: np.random.Generator) -> tuple[dict, dict]:
    """Minimal but schema-complete fake (fitted, derived) pair with correct key/shape structure."""
    d, n_anc, n_held, ph = 6, 4, 3, 2
    n_state = n_anc + n_held + 2
    fitted_slices = {}
    derived = {}
    for skey in c2m._SLICE_KEYS:
        a_c2 = rng.normal(size=(n_state, n_state)) * 0.1
        fitted_slices[skey] = {
            "b": 24,
            "st_pre": rng.normal(size=(30, n_state)),
            "mu_h": rng.normal(size=(n_held,)),
            "obs_anc_spon": rng.normal(size=(30, n_anc)),
            "a_c2": a_c2,
            "q_c2_opt": rng.normal(size=(n_state, n_state)),
            "c_all_anc": rng.normal(size=(n_anc, n_state)),
            "c_held_aug": rng.normal(size=(n_held, n_state)),
            "r_d1": 0.05,
            "r_a3": np.diag(rng.uniform(0.01, 0.1, size=n_anc)),
            "task_order": list(rng.permutation(n_anc)),
            "c1_slice_ref": {"A0": {"24": {"online_r_real": 1.5}}},
        }
        sl = {
            "w_task": rng.normal(size=(n_state, n_state)),
            "c_stack": rng.normal(size=(ph * n_held, n_state)),
            "sig_qr": rng.normal(size=(ph * n_held, ph * n_held)),
        }
        for bb in c2m._BACKBONE_KEYS:
            sl[bb] = {
                "om_diag_pos": rng.uniform(0, 0.1, size=n_anc),
                "om_psd": rng.normal(size=(n_anc, n_anc)),
                "c0_cov": rng.normal(size=(n_state, n_state)),
                "best_lam": 1.0,
                "cv_meta": {"best_lam": 1.0, "best_val_mse": 0.5, "grid_mse": {"0.0": 0.6, "1.0": 0.5}},
            }
        derived[skey] = sl
    fitted = {
        "f_idx": 3,
        "name": "fish_fake",
        "st_held": rng.normal(size=(40, n_held)),
        "n_anc": n_anc,
        "n_held": n_held,
        "fitted_slices": fitted_slices,
    }
    return fitted, derived


def test_bundle_bridge_roundtrip_bitwise(tmp_path):
    rng = _rng(11)
    fitted, derived = _fake_fitted_derived(rng)
    arrays, meta = c2m.bundle_to_store(fitted, derived)
    zstore.write_fish_bundle(tmp_path, 3, arrays, meta)
    loaded = zstore.load_fish_bundle(tmp_path, 3, verify=False)
    f2, d2 = c2m.store_to_bundle(loaded["arrays"], loaded["meta"])
    # Re-serialize the reconstruction: must be bitwise identical in every array.
    arrays2, meta2 = c2m.bundle_to_store(f2, d2)
    assert not zstore.diff_arrays(arrays, arrays2)
    assert meta2 == meta
    # Scalars and integer orders survive with correct python types.
    for skey in c2m._SLICE_KEYS:
        assert f2["fitted_slices"][skey]["b"] == 24
        assert isinstance(f2["fitted_slices"][skey]["b"], int)
        assert f2["fitted_slices"][skey]["task_order"] == fitted["fitted_slices"][skey]["task_order"]
        assert all(isinstance(v, int) for v in f2["fitted_slices"][skey]["task_order"])
        assert f2["fitted_slices"][skey]["r_d1"] == pytest.approx(0.05, rel=0, abs=0)
    assert isinstance(d2[c2m._SLICE_KEYS[0]][c2m._BACKBONE_KEYS[0]]["best_lam"], float)
