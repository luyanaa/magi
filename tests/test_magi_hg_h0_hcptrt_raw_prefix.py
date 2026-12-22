import copy
from datetime import datetime

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from experiments.magi_hg_round import h0_hcptrt_raw_audit as main
from experiments.magi_hg_round import h0_hcptrt_raw_operator as run
from experiments.magi_hg_round.h0_hcptrt_projection import AuditError
from experiments.magi_hg_round.launch_contract import pinned_json


@pytest.fixture(scope="module")
def protocol():
    return pinned_json(main.PROTOCOL)


@pytest.fixture
def spec(protocol):
    cfg = copy.deepcopy(protocol["replay"])
    cfg["shape"] = [32, 30, 26, 144]
    cfg["calibration"]["mask_min_voxels"] = 200
    return cfg


def volume(shape):
    a, b, c = np.indices(shape, dtype=np.float32)
    r = ((a - 14) / 10)**2 + ((b - 15) / 9)**2 + ((c - 12) / 7)**2
    texture = np.sin(a + .4 * c) + np.cos(b * 1.3 + a / 2) + np.sin(c * .63)
    h = 800 * np.exp(-2 * r) * (1 + .15 * texture)
    return h * (r < 1.2)


def test_phase_correlation_alignment_and_nonwrap_availability(spec):
    ref = volume(spec["shape"][:3])
    moving, _ = run.translate_nonwrap(ref, np.array([2, -1, 1]))
    taper = run.hann(ref.shape)
    sigma = spec["motion"]["highpass_sigma_voxels"]
    shift = run.phase_shift(run.spectrum(ref, taper, sigma), moving, taper, sigma)
    np.testing.assert_array_equal(shift, [-2, 1, -1])
    aligned, visible = run.translate_nonwrap(moving, shift)
    assert not visible[-2:].any() and not visible[:, 0].any()
    np.testing.assert_allclose(aligned[visible], ref[visible])


def test_physical_nifti_geometry_matches_itk_axis_and_vector_sign():
    a = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    aff = np.array([[0., -2., 0., 11.], [2., 0., 0., 33.], [0., 0., 3., 4.], [0., 0., 0., 1.]])
    image = run.itk_image(a, aff)
    index = (2, 1, 4)
    xyz_ras = (aff @ (*index, 1))[:3]
    np.testing.assert_allclose(image.TransformIndexToPhysicalPoint(index), xyz_ras * (-1, -1, 1))
    assert image.GetPixel(index) == a[index]
    np.testing.assert_array_equal(run.xyz(image), a)


def test_readout_does_not_turn_unavailable_motion_padding_into_signal(spec):
    cfg = spec["readout"]
    labels = np.array([1] * 20 + [2] * 20).reshape(40, 1, 1)
    index = run.Index.from_grid(labels, 2, cfg)
    data = np.array([7.] * 20 + [4.] * 20).reshape(40, 1, 1)
    mask = np.ones((40, 1, 1), dtype=bool)
    mask[:11] = False
    data[:11] = 1e8
    out = index.read(data, mask)
    assert np.isnan(out[0]) and out[1] == 4.
    mask[10] = True
    data[10] = 7
    np.testing.assert_array_equal(index.read(data, mask), [7., 4.])


def test_fixed_calibration_does_not_emit_early_or_read_withheld(spec):
    base = volume(spec["shape"][:3])
    called = []
    def just_delivered(i):
        assert i not in spec["withheld_indices_zero_based"]
        called.append(i)
        return base + (i / 100.)
    n = 27
    avail = np.array([i not in spec["withheld_indices_zero_based"] for i in range(n)])
    out = run.replay(just_delivered, avail, np.eye(4), 1.49, None, spec)
    assert called == [i for i in range(4, n) if avail[i]]
    assert out.fit_info["fit_volumes_used"] == 11
    assert np.isnan(out.native[:16]).all() and np.isnan(out.native[19]).all()
    assert np.isnan(out.release_s[:16]).all() and np.isnan(out.release_s[19])
    assert out.release_s[16] == pytest.approx(17 * 1.49)
    before_fit = run.replay(lambda i: pytest.fail("Read before the calibration edge"), avail[:15], np.eye(4), 1.49, None, spec)
    assert not before_fit.fit_info and np.isnan(before_fit.native).all()
    flags = avail.copy()
    flags[7:16] = False
    with pytest.raises(AuditError, match="Not enough delivered finite calibration volumes"):
        run.replay(lambda i: base, flags, np.eye(4), 1.49, None, spec)


def test_raw_mutation_probes_rebuild_the_calibration_and_detect_controls(spec):
    raw = volume(spec["shape"][:3])
    report = run.audit(lambda i: raw * (1. + i / 500.), np.eye(4), 1.49, None, spec)
    assert report["native_prefix_pass"] and not report["atlas_prefix_pass"]
    assert report["delivered_gain_detected"] and report["acausal_reference_detected"]
    assert report["fit"]["fit_volumes_used"] == 11
    assert {r["name"] for r in report["interventions"]} == {"truncated", "future_nan", "future_large", "withheld_nan", "withheld_large"}
    assert len(report["interventions"]) == 8
    assert all(r["native"]["compared_values"] > 0 and r["native"]["max_abs_delta"] == 0 for r in report["interventions"])


def test_template_translation_uses_fixed_to_moving_lps_coordinates(spec):
    a = volume(spec["shape"][:3])
    mask = run.foreground(a, spec["calibration"])
    # Cycle label IDs only inside the same mask: each should retain support.
    levels = np.zeros(a.shape, dtype=np.int16)
    levels[mask] = np.arange(mask.sum()) % 100 + 1
    moving_affine = np.eye(4)
    moving_affine[:3, 3] = (6., -5., 3.)
    template = run.Template.load(nib.Nifti1Image(a, moving_affine), nib.Nifti1Image(mask.astype(np.uint8), moving_affine),
                                 nib.Nifti1Image(levels, moving_affine))
    cfg = {**spec["registration"], "iterations_per_level": 5, "sampling_fraction": 1.0,
           "smoothing_sigmas_mm": [0.0], "shrink_factors": [1]}
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    labels, transform, qc = run.fit_template(a, mask, np.eye(4), template, cfg, spec["readout"])
    assert qc["coarse_gate_pass"] and qc["mask_dice"] >= 0.98
    assert len(labels.sizes) == 100 and (labels.sizes >= 10).all()
    np.testing.assert_allclose(transform[3:], [-6., 5., 3.], atol=0.5, rtol=0)
    assert np.abs(transform[:3]).max() < 0.05


def _mock_dates(monkeypatch, primary, beta, compatible):
    accessed = []
    def time(_, source, path):
        table = primary if source["revision"] == "main" else beta
        accessed.append((source["revision"], path))
        if table.get(path) is None:
            raise main.prior.HttpMiss(404)
        return table[path]
    def identity(_, source, target):
        assert source["revision"] == "other"
        if target["path"] not in compatible:
            raise AuditError("Canonical raw digest changed")
    monkeypatch.setattr(main.prior, "_acquisition", time)
    monkeypatch.setattr(main, "original_key", identity)
    return accessed


def _ordered_pair():
    return ([{"session": "one", "path": "a"}, {"session": "two", "path": "b"}],
            {"hcptrt_revision": "other", "catalog": "conp", "catalog_revision": "lock"})


def test_no_switch_of_release_if_primary_actually_fails_day_order(monkeypatch):
    day1, day2 = datetime(2020, 1, 1, 8), datetime(2020, 1, 1, 9)
    accessed = _mock_dates(monkeypatch, {"a": day1, "b": day2}, {}, {"a", "b"})
    pair, fallback = _ordered_pair()
    out = main.lookup_days(None, {"revision": "main"}, pair, fallback)
    assert out["decision"]["release_axis_day_difference"] == 0 and not out["decision"]["pass"]
    assert accessed == [("main", "a"), ("main", "b")]


def test_different_alternate_image_does_not_unlock_dates(monkeypatch):
    date = datetime(2020, 1, 1, 8)
    accessed = _mock_dates(monkeypatch, {"a": date}, {"a": date, "b": datetime(2020, 1, 11, 8)}, {"a"})
    pair, fallback = _ordered_pair()
    out = main.lookup_days(None, {"revision": "main"}, pair, fallback)
    assert not out["decision"]["pass"] and not out["alternate"]["date_rows_attempted"]
    assert all(origin != "other" for origin, _ in accessed)


def test_complete_alternate_axis_can_verify_but_two_partial_axes_cannot(monkeypatch):
    primary = {"a": datetime(2020, 1, 1, 8)}
    other = {"b": datetime(2002, 1, 13, 8)}
    _mock_dates(monkeypatch, primary, other, {"a", "b"})
    pair, fallback = _ordered_pair()
    first = main.lookup_days(None, {"revision": "main"}, pair, fallback)
    assert not first["decision"]["pass"] and first["alternate"]["date_rows_attempted"]
    other["a"] = datetime(2002, 1, 3, 12)
    second = main.lookup_days(None, {"revision": "main"}, pair, fallback)
    assert second["source_of_decision"] == "alternate_same_axis" and second["decision"]["release_axis_day_difference"] == 10
    assert "2002-" not in str(second) and "2020-" not in str(second)
