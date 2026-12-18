"""Unit tests for H1-Cov-R + H1-Cov-Cal extraction, calibration, LOSO, and preflight."""
from hashlib import sha256
import json

import nibabel as nib
from nibabel.cifti2 import BrainModelAxis, Cifti2Image, SeriesAxis
import numpy as np

from experiments.magi_hg_round import h0_l_r2c as extraction
from experiments.magi_hg_round import h1_cov_r
from experiments.magi_hg_round import h1_multivariate as h1


def _make_synth_cifti(tmp_path, n_frames: int, n_nss: int):
    rng = np.random.default_rng(7)
    data = rng.normal(size=(n_frames, 91282)).astype(np.float32)
    ml = np.zeros(32492, dtype=bool)
    ml[:29696] = True
    mr = np.zeros(32492, dtype=bool)
    mr[:29716] = True
    bm_left = BrainModelAxis.from_mask(ml, name='CIFTI_STRUCTURE_CORTEX_LEFT')
    bm_right = BrainModelAxis.from_mask(mr, name='CIFTI_STRUCTURE_CORTEX_RIGHT')
    ijk = np.column_stack([np.arange(31870), np.zeros(31870, dtype=int), np.zeros(31870, dtype=int)])
    bm_sub = BrainModelAxis('CIFTI_STRUCTURE_OTHER', voxel=ijk, affine=np.eye(4), volume_shape=(31870, 1, 1))
    ax1 = bm_left + bm_right + bm_sub
    ax0 = SeriesAxis(start=0.0, step=2.2, size=n_frames)
    img = Cifti2Image(data, (ax0, ax1))
    path = tmp_path / f'test_{n_frames}.dtseries.nii'
    nib.save(img, path)
    lines = ['framewise_displacement\tnon_steady_state_outlier00']
    for i in range(n_frames):
        flag = '1' if i < n_nss else '0'
        lines.append(f'0.1\t{flag}')
    conf_bytes = ('\n'.join(lines) + '\n').encode()
    labels = ((np.arange(64984, dtype=np.int32) % 100) + 1)
    return path, conf_bytes, labels


def test_extract_scan_general_matches_r2c_and_accepts_817(tmp_path):
    p818, c818, labels = _make_synth_cifti(tmp_path, 818, 4)
    ref = extraction.extract_scan(p818, c818, labels, None)
    got = h1_cov_r.extract_scan_general(p818, c818, labels, min_len=773)
    assert got['scorable'] and ref['scorable']
    assert got['digest'] == ref['digest']
    assert np.array_equal(got['matrix'], ref['matrix'])

    p817, c817, labels2 = _make_synth_cifti(tmp_path, 817, 4)
    got817 = h1_cov_r.extract_scan_general(p817, c817, labels2, min_len=773)
    assert got817['scorable'] and got817['L'] == 813


def test_calibration_preserves_correlation_and_shifts_coverage():
    rng = np.random.default_rng(13)
    # Build synthetic under-dispersed baseline days
    ctx = rng.normal(size=(4, 8, 27, 100))
    tru = rng.normal(scale=1.6, size=(4, 8, 4, 100))
    cal = h1_cov_r.calibrate_from_baseline(ctx, tru, (0.5, 4.0))
    assert cal['alpha_var']['local'] > 1.2
    assert cal['alpha_q90']['local'] > 1.2
    assert cal['alpha_var']['corr_own'] == cal['alpha_var']['local']

    # Scaling Q by alpha preserves correlation matrix identically.
    q = rng.normal(size=(100, 100))
    q = q @ q.T / 100.0 + np.eye(100) * 0.1
    q_scaled = cal['alpha_q90']['own'] * q
    r0 = q / np.sqrt(np.outer(np.diag(q), np.diag(q)))
    r1 = q_scaled / np.sqrt(np.outer(np.diag(q_scaled), np.diag(q_scaled)))
    assert np.allclose(r0, r1, atol=1e-12)


def test_loso_removes_subject_from_both_recipient_and_donor_roles():
    proto = json.loads(h1_cov_r.PROTOCOL.read_text())
    rng = np.random.default_rng(91)
    sim = h1_cov_r._evaluate(
        proto,
        lambda key: (
            {
                'scorable': True,
                'matrix': rng.normal(size=(814, 100)),
                'digest': '0' * 64,
                'L': 814,
                'n_nss': 4,
                'fd_mean_mm': 0.1,
                'fd_frac_gt_0p5': 0.0,
                'fd_win_frac_gt_0p5': 0.0,
            },
            {},
        ),
    )
    assert len(sim['eligible_subjects']) == 7
    assert len(sim['days']) == 42
    assert sim['max_dense_error'] <= 1e-9
    loso = sim['summary']['contrasts']['own_minus_swap']['leave_one_subject_out']
    assert set(loso) == set(proto['subjects'])
