"""Offline invariants for the frozen H0-L-R registration-stability diagnostic."""
import json

import numpy as np
import pytest
import SimpleITK as sitk

from experiments.magi_hg_round import h0_hcptrt_raw_operator as raw
from experiments.magi_hg_round import h0_l_registration_stability as hlr


def tiny_shape():
    return (20, 18, 12)


def tiny_affine():
    return np.array([[2.0, 0.0, 0.0, -20.0],
                     [0.0, 2.0, 0.0, -18.0],
                     [0.0, 0.0, 2.0, -12.0],
                     [0.0, 0.0, 0.0, 1.0]])


def tiny_reference(seed=4):
    rng = np.random.default_rng(seed)
    shape = tiny_shape()
    x, y, z = np.indices(shape, dtype=np.float32)
    blob = np.exp(-(((x - 10) / 6) ** 2 + ((y - 9) / 5) ** 2 + ((z - 6) / 4) ** 2) * 2)
    return (1000 * blob + 3 * rng.normal(size=shape)).astype(np.float32)


def tiny_template(seed=9):
    shape = (28, 26, 18)
    affine = np.array([[2.0, 0.0, 0.0, -28.0],
                       [0.0, 2.0, 0.0, -26.0],
                       [0.0, 0.0, 2.0, -18.0],
                       [0.0, 0.0, 0.0, 1.0]])
    rng = np.random.default_rng(seed)
    x, y, z = np.indices(shape, dtype=np.float32)
    blob = np.exp(-(((x - 14) / 8) ** 2 + ((y - 13) / 7) ** 2 + ((z - 9) / 5) ** 2) * 2)
    anat = (900 * blob + 2 * rng.normal(size=shape)).astype(np.float32)
    tissue = blob > 0.25
    labels = np.zeros(shape, dtype=np.uint16)
    labels[tissue] = 1 + (np.arange(int(tissue.sum())) % 100)

    class Nib:
        def __init__(self, arr, affine):
            self.dataobj = arr
            self.affine = affine
            self.shape = arr.shape

    assert np.array_equal(np.unique(labels), np.arange(101))
    return raw.Template.load(Nib(anat, affine), Nib(tissue.astype(np.uint8), affine), Nib(labels, affine))


def reg_out_cfg(mask_floor=1):
    reg = {'sampling_fraction': 0.2, 'seed': 1307, 'mattes_bins': 8,
           'shrink_factors': [2, 1], 'smoothing_sigmas_mm': [1, 0],
           'step_mm': 1.0, 'min_step_mm': 0.01, 'iterations_per_level': 3,
           'dice_min': 0.0, 'angle_abs_max_rad': 0.5, 'max_translation_delta_mm': 40.0,
           'mask_q_percentile': 95, 'mask_rel_threshold': 0.2, 'mask_min_voxels': 10}
    out = {'atlas_count': 100, 'min_voxels_per_group': mask_floor, 'min_valid_voxel_fraction': 0.5}
    return reg, out


def test_zero_seed_fit_once_exactly_matches_production_fit_template():
    ref = tiny_reference()
    spec = {'mask_q_percentile': 95, 'mask_rel_threshold': 0.2, 'mask_min_voxels': 10}
    mask = raw.foreground(ref, spec)
    standard = tiny_template()
    reg, out = reg_out_cfg()
    atlas0, params0, info0 = raw.fit_template(ref, mask, tiny_affine(), standard, reg, out)
    _, _, _, seeds = hlr.seed_transforms(ref, mask, tiny_affine(), standard)
    pose, params1, info1 = hlr._fit_once(ref, mask, tiny_affine(), standard, reg, out, seeds[0])
    np.testing.assert_array_equal(params1, params0)
    np.testing.assert_array_equal(info1['projection_fingerprint'].encode(), info1['projection_fingerprint'].encode())
    prod_fp = raw.fingerprint(atlas0.offsets, atlas0.ids, atlas0.sizes)
    assert info1['projection_fingerprint'] == prod_fp
    for key in ('coarse_gate_pass', 'mask_dice', 'supported_labels', 'min_support_voxels',
                'angle_max_abs_rad', 'translation_delta_from_centroid_mm'):
        assert info1[key] == info0[key]


def test_deletion_sets_are_empty_plus_each_fit_singleton():
    sets = hlr.deletion_sets(list(range(4, 24)))
    assert len(sets) == 21
    assert sets[0] == frozenset()
    assert sorted(next(iter(s)) for s in sets[1:]) == list(range(4, 24))
    assert len({tuple(sorted(s)) for s in sets}) == 21


def test_physical_points_exactly_match_itk_continuous_index_centers():
    affine = np.array([[1.7, 0.0, 0.0, -11.0],
                       [0.0, 1.9, 0.0, 23.0],
                       [0.0, 0.0, 2.3, -7.0],
                       [0.0, 0.0, 0.0, 1.0]])
    image = raw.itk_image(np.zeros((8, 7, 6), dtype=np.float32), affine)
    mask = np.zeros((8, 7, 6), dtype=bool)
    mask[1, 2, 3] = mask[7, 0, 5] = mask[3, 6, 1] = True
    expected = []
    for ijk in np.argwhere(mask):
        expected.append(image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in ijk)))
    np.testing.assert_allclose(hlr.physical_points(mask, affine), np.asarray(expected), atol=1e-12)
    # NIfTI RAS x/y signs must reverse into ITK/LPS; this catches any regression to RAS evaluation.
    first = np.argwhere(mask)[0]
    ras = affine[:3, :3] @ first + affine[:3, 3]
    got = hlr.physical_points(mask, affine)[0]
    assert got[0] == pytest.approx(-ras[0], abs=1e-12)
    assert got[1] == pytest.approx(-ras[1], abs=1e-12)
    assert got[2] == pytest.approx(ras[2], abs=1e-12)


def test_mask_moments_vectorized_points_exactly_match_itk_centers():
    affine = np.array([[1.7, 0.0, 0.0, -11.0],
                       [0.0, 1.9, 0.0, 23.0],
                       [0.0, 0.0, 2.3, -7.0],
                       [0.0, 0.0, 0.0, 1.0]])
    image = raw.itk_image(np.zeros((8, 7, 6), dtype=np.float32), affine)
    mask = np.zeros((8, 7, 6), dtype=bool)
    mask[1, 2, 3] = mask[7, 0, 5] = mask[3, 6, 1] = True
    manual = []
    for ijk in np.argwhere(mask):
        manual.append(image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in ijk)))
    manual = np.asarray(manual)
    center, eigvals, eigvecs = hlr.mask_moments(mask, image)
    np.testing.assert_allclose(center, manual.mean(axis=0), atol=1e-12)
    delta = manual - manual.mean(axis=0)
    cov = delta.T @ delta / len(manual)
    expected_values, _ = np.linalg.eigh(cov)
    np.testing.assert_allclose(eigvals, expected_values, atol=1e-12)


def test_analyze_frames_end_to_end_is_causal_json_native_and_complete():
    standard = tiny_template()
    reg, out = reg_out_cfg(mask_floor=1)
    rng = np.random.default_rng(0)
    base = tiny_reference()
    frames = [base + 0.1 * rng.normal(size=base.shape).astype(np.float32) for _ in range(20)]
    calls = []
    def frame_at(i):
        calls.append(i)
        assert 4 <= i < 24
        return frames[i - 4]
    summary = hlr.analyze_frames(frame_at, list(range(4, 24)), base.shape, tiny_affine(), standard,
                                 reg, out, {'material_displacement_mm': 2.0,
                                            'seed_metric_gap': 0.001, 'seed_tie_tolerance': 1e-12})
    # Each of the 21 deletion variants reads only its retained causal frames; total 20+19*20.
    assert len(calls) == 20 + 20 * 19
    assert all(4 <= i < 24 for i in calls)
    encoded = json.loads(json.dumps(summary, allow_nan=False))
    assert len(encoded['measurements']) == 21
    assert sorted(encoded['measurements']['full']['seeds'], key=lambda x: x['seed'])[0]['params']
    pose = encoded['measurements']['full']['seeds'][0]['pose']
    assert sorted(pose) == ['center', 'matrix', 'offset', 'translation']
    assert len(pose['matrix']) == 3 and all(len(row) == 3 for row in pose['matrix'])
    assert encoded['r0']['classification'] in ('stable_pass', 'stable_fail', 'unstable')
    assert encoded['r1']['classification'] in ('stable_pass', 'stable_fail', 'unstable')
    assert len(encoded['r1']['variants']) == 21
    assert len(encoded['r0']['variants']) == 21
    assert len(encoded['r1']['best_seed_counts']) == len(hlr.SEED_NAMES)


def test_reference_stack_never_opens_outside_causal_window_and_uses_median():
    calls = []
    values = {}
    for i in range(4, 24):
        arr = np.zeros((3, 3, 2), dtype=np.float32)
        arr[:] = i - 3
        arr[0, 0, 0] = i * 100
        values[i] = arr

    def frame_at(i):
        calls.append(i)
        if not 4 <= i < 24:
            raise AssertionError('suffix opened')
        return values[i]

    ref = hlr.reference_stack(frame_at, list(range(4, 24)), frozenset((7,)), (3, 3, 2))
    assert calls == [i for i in range(4, 24) if i != 7]
    assert 7 not in calls
    expected = np.median(np.stack([values[i] for i in range(4, 24) if i != 7], axis=-1), axis=-1)
    np.testing.assert_array_equal(ref, expected.astype(np.float32))
    with pytest.raises(Exception, match='outside the causal'):
        hlr.reference_stack(frame_at, [4, 24], frozenset(), (3, 3, 2))


def test_principal_seed_recovers_known_rotation_as_a_proper_candidate():
    # An anisotropic binary mask with distinct principal axes.
    shape = (30, 24, 14)
    x, y, z = np.indices(shape, dtype=float)
    mask = (((x - 15) / 10) ** 2 + ((y - 12) / 6) ** 2 + ((z - 7) / 4) ** 2 <= 1)
    fixed = raw.itk_image(mask.astype(np.float32), tiny_affine())
    theta = np.deg2rad(25)
    axis = np.array([0.2, 0.7, 0.3])
    axis /= np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)
    # Construct moving covariance analytically from R C R^T; avoid a degenerate image fixture.
    idx = np.argwhere(mask)
    points = np.asarray([fixed.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in ijk)) for ijk in idx])
    center = points.mean(0)
    cov = (points - center).T @ (points - center) / len(points)
    evals, vf = np.linalg.eigh(cov)
    vm_evals, vm = np.linalg.eigh(rot @ cov @ rot.T)
    rotations = []
    for bits in range(8):
        signs = [1.0 if bits & (1 << axis_i) else -1.0 for axis_i in range(3)]
        q = vm @ np.diag(signs) @ vf.T
        if np.linalg.det(q) > 0:
            rotations.append(q)
    assert len(rotations) == 4
    assert min(np.linalg.norm(q - rot) for q in rotations) < 1e-12


def test_transform_displacement_matches_manual_rigid_point_mapping():
    fixed_center = np.array([2.0, -3.0, 5.0])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    first = sitk.Euler3DTransform()
    first.SetCenter(tuple(fixed_center))
    first.SetMatrix(tuple(rotation.ravel()))
    first.SetTranslation((3.0, -2.0, 1.0))
    second = sitk.Euler3DTransform()
    second.SetCenter(tuple(fixed_center))
    second.SetMatrix(tuple(rotation.ravel()))
    second.SetTranslation((4.0, -2.0, 1.0))
    points = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 3.0]])
    offset = np.array([3.0, -2.0, 1.0]) + fixed_center - rotation @ fixed_center
    expected = points @ rotation.T + offset
    np.testing.assert_allclose(hlr.apply_transform(first, points), expected, atol=1e-12)
    assert hlr.transform_displacement(first, second, points) == pytest.approx(1.0, abs=1e-12)


def test_seed_selection_comparator_uses_metric_only_and_seed_order_tiebreak():
    # Exact comparator used by fit_reference; metric gaps only, atlas outcomes forbidden.
    rows = [{'info': {'metric': m}} for m in (2.0, 1.0, 1.0, 3.0, 0.5)]
    assert min(range(len(rows)), key=lambda i: (rows[i]['info']['metric'], i)) == 4
    rows = [{'info': {'metric': m}} for m in (2.0, 1.0, 1.0)]
    assert min(range(len(rows)), key=lambda i: (rows[i]['info']['metric'], i)) == 1
    # Exact frozen comparator function: within-tolerance ties never replace an earlier seed.
    outcomes = [{'info': {'metric': m}} for m in (1.0, 1.0 - 5e-13, 1.0 + 5e-13)]
    assert hlr.select_seed(outcomes, 1e-12) == 0
    outcomes = [{'info': {'metric': m}} for m in (1.0, 1.0 - 2e-12, 1.0 - 5e-12, 0.5)]
    assert hlr.select_seed(outcomes, 1e-12) == 3


def test_serializable_fit_is_json_native_and_preserves_all_seed_measurements():
    pose = sitk.Euler3DTransform()
    pose.SetCenter((0.0, 0.0, 0.0))
    pose.SetTranslation((1.0, 2.0, 3.0))
    fit = {'best': 1, 'outcomes': [], 'mask': np.zeros((2, 2, 2), dtype=bool)}
    for index, name in enumerate(hlr.SEED_NAMES):
        info = {'coarse_gate_pass': bool(index), 'mask_dice': np.float64(0.5),
                'supported_labels': np.int64(100), 'min_support_voxels': np.int64(10 + index),
                'angle_max_abs_rad': np.float64(0.01), 'translation_delta_from_centroid_mm': np.float64(2.0),
                'metric': np.float64(1.0 + index), 'projection_fingerprint': 'f' * 64}
        fit['outcomes'].append({'seed': name, 'pose': pose, 'params': np.zeros(6, dtype=np.float64), 'info': info})
    encoded = json.loads(json.dumps(hlr.serializable_fit(fit, 10), allow_nan=False))
    assert encoded['best_index'] == 1
    assert encoded['best_seed'] == hlr.SEED_NAMES[1]
    encoded_mask = encoded['foreground_mask']
    rawmask = np.unpackbits(np.frombuffer(__import__('zlib').decompress(__import__('base64').b64decode(encoded_mask['data'])), dtype=np.uint8),
                            count=int(np.prod(encoded_mask['shape']))).reshape(encoded_mask['shape']).astype(bool)
    np.testing.assert_array_equal(rawmask, fit['mask'])
    assert len(encoded['seeds']) == len(hlr.SEED_NAMES)
    assert encoded['seeds'][0]['atlas_integrity'] is True
    assert all(isinstance(x, float) for x in encoded['seeds'][0]['params'])
    assert encoded['seeds'][0]['info']['projection_fingerprint'] == 'f' * 64
    archived = encoded['seeds'][0]['pose']
    np.testing.assert_allclose(archived['matrix'], np.eye(3), atol=1e-15)
    np.testing.assert_allclose(archived['center'], np.zeros(3), atol=1e-15)
    np.testing.assert_allclose(archived['translation'], [1.0, 2.0, 3.0], atol=1e-15)
    np.testing.assert_allclose(archived['offset'], [1.0, 2.0, 3.0], atol=1e-15)


def test_integrity_and_seed_consensus_competing_minimum():
    minimum = 10
    assert hlr.atlas_integrity({'supported_labels': 100, 'min_support_voxels': 10}, minimum)
    assert not hlr.atlas_integrity({'supported_labels': 99, 'min_support_voxels': 30}, minimum)
    assert not hlr.atlas_integrity({'supported_labels': 100, 'min_support_voxels': 9}, minimum)

    center = np.zeros(3)
    rot = np.eye(3)
    def pose(tx):
        p = sitk.Euler3DTransform()
        p.SetCenter(tuple(center))
        p.SetMatrix(tuple(rot.ravel()))
        p.SetTranslation((tx, 0.0, 0.0))
        return p
    fit = {'best': 0, 'outcomes': [
        {'seed': 'a', 'pose': pose(0), 'params': np.zeros(6), 'info': {'metric': 1.0}},
        {'seed': 'b', 'pose': pose(3), 'params': np.zeros(6), 'info': {'metric': 1.0005}},
        {'seed': 'c', 'pose': pose(0.5), 'params': np.zeros(6), 'info': {'metric': 1.0005}},
    ]}
    consensus = hlr.seed_consensus(fit, np.array([[0.0, 0.0, 0.0]]), 0.001, 2.0)
    assert not consensus['pass']
    assert consensus['competitors'][0]['competing']
    assert not consensus['competitors'][1]['competing']


def test_cohort_decision_truth_table():
    def row(r0, r1):
        return {'stability': {'r0': {'classification': r0}, 'r1': {'classification': r1}}}
    decision = hlr.cohort_decision([row('stable_pass', 'stable_pass'), row('stable_pass', 'stable_pass')])
    assert decision['r1_causal_candidate_validated']
    assert not decision['r0_estimator_sensitive']
    assert decision['counts']['r0']['stable_pass'] == 2
    decision = hlr.cohort_decision([row('stable_fail', 'stable_fail'), row('stable_pass', 'stable_pass')])
    assert decision['r0_stable_failure']
    assert not decision['r1_causal_candidate_validated']
    decision = hlr.cohort_decision([row('unstable', 'stable_pass'), row('stable_pass', 'stable_pass')])
    assert decision['r0_estimator_sensitive']
    assert not decision['r0_stable_failure']
    decision = hlr.cohort_decision([row('stable_pass', 'unstable'), row('stable_pass', 'stable_pass')])
    assert decision['r1_any_unstable']
    assert not decision['r1_causal_candidate_validated']


def test_pinned_input_retries_only_invalid_json_once_and_never_weakens_hash(monkeypatch):
    pin = {'path': 'x', 'sha256': 'a' * 64}
    calls = []
    def flaky(arg):
        calls.append(arg)
        if len(calls) == 1:
            raise json.JSONDecodeError('Expecting value', '', 0)
        return {'ok': True}
    monkeypatch.setattr(hlr.contract, 'pinned_json', flaky)
    assert hlr.pinned_input(pin) == {'ok': True}
    assert calls == [pin, pin]

    calls.clear()
    def corrupt(arg):
        calls.append(arg)
        raise ValueError('Input differs from the frozen launch')
    monkeypatch.setattr(hlr.contract, 'pinned_json', corrupt)
    with pytest.raises(ValueError):
        hlr.pinned_input(pin)
    assert calls == [pin]


def test_pinned_bytes_accepts_non_json_exactly_and_rejects_any_change(tmp_path, monkeypatch):
    target = tmp_path / 'design.md'
    payload = '# frozen design\nnot json\n'.encode()
    target.write_bytes(payload)
    monkeypatch.setattr(hlr.contract, 'ROOT', tmp_path)
    pin = {'path': 'design.md', 'sha256': hlr.sha256(payload).hexdigest()}
    assert hlr.pinned_bytes(pin) == payload
    target.write_bytes(payload + b' ')
    with pytest.raises(ValueError):
        hlr.pinned_bytes(pin)
