"""Offline unit tests for P0-C HNU1-B/C registration counterfactual & causality audit."""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

from experiments.magi_hg_round import hnu1_admission_probe as h1a
from experiments.magi_hg_round import hnu1_counterfactual_audit as h1c


def test_ras_to_lps_matrix_conversion_and_simpleitk_parity() -> None:
    import SimpleITK as sitk

    rig_ras = h1a.rigid_matrix_6dof(np.array([4.0, -3.0, 2.5, 0.05, -0.04, 0.08]))
    rig_lps = h1c.ras_affine_to_lps(rig_ras)
    pt_ras = np.array([12.0, -7.0, 9.0, 1.0])
    out_ras = (rig_ras @ pt_ras)[:3]
    pt_lps = np.array([-12.0, 7.0, 9.0, 1.0])
    out_lps = (rig_lps @ pt_lps)[:3]
    assert np.allclose([-out_lps[0], -out_lps[1], out_lps[2]], out_ras, atol=1e-12)

    # Synthetic MNI atlas + ITK affine .h5 equivalence between SimpleITK Resample and NumPy/SciPy
    tmp_dir = Path("/tmp")
    pid = os.getpid()
    atlas_p = tmp_dir / f"test_hnu1_cf_atlas_{pid}.nii.gz"
    bold_p = tmp_dir / f"test_hnu1_cf_bold_{pid}.nii.gz"
    h5_p = tmp_dir / f"test_hnu1_cf_xfm_{pid}.h5"
    try:
        atlas_arr = np.zeros((16, 16, 12), dtype=np.int32)
        atlas_arr[4:12, 4:12, 3:9] = 1
        atlas_arr[8:12, 4:12, 3:9] = 2
        atlas_aff = np.diag([2.0, 2.0, 2.0, 1.0])
        nib.save(nib.Nifti1Image(atlas_arr, atlas_aff), atlas_p)

        rng = np.random.default_rng(10)
        bold_arr = 500.0 + rng.normal(scale=5.0, size=(16, 16, 12, 20))
        nib.save(nib.Nifti1Image(bold_arr.astype(np.float32), atlas_aff), bold_p)

        aff = sitk.AffineTransform(3)
        aff.SetTranslation([2.0, 0.0, 0.0])
        comp_w = sitk.CompositeTransform(3)
        comp_w.AddTransform(aff)
        sitk.WriteTransform(comp_w, str(h5_p))

        xfms = [
            {
                "kind": "affine",
                "type": "AffineTransform",
                "center": np.zeros(3, dtype=np.float64),
                "matrix": np.eye(3, dtype=np.float64),
                "translation": np.array([2.0, 0.0, 0.0], dtype=np.float64),
            }
        ]
        lbl_np = h1c.extract_schaefer_labels_numpy((16, 16, 12), atlas_aff, np.eye(4), xfms, atlas_arr.astype(np.float64), atlas_aff)
        _, lbl_sitk, _ = h1c.extract_schaefer_via_simpleitk(bold_p, atlas_p, h5_p, np.eye(4), bold_arr, min_voxels=5)
        assert float(np.mean(lbl_np == lbl_sitk)) == 1.0
        assert sitk.Version_MajorVersion() >= 2
    finally:
        for p in (atlas_p, bold_p, h5_p):
            if p.exists():
                p.unlink()


def test_causal_ar1_self_vs_other_synthetic() -> None:
    rng = np.random.default_rng(123)
    p, t_len = 12, 300
    # Two subjects with distinct innovation correlation blocks
    a_sub1 = np.eye(p)
    a_sub1[:6, :6] += 0.6
    l1 = np.linalg.cholesky(a_sub1)
    a_sub2 = np.eye(p)
    a_sub2[6:, 6:] += 0.6
    l2 = np.linalg.cholesky(a_sub2)

    items_c0 = []
    for sub, l_mat in (("s1", l1), ("s2", l2)):
        for ses in ("ses-1", "ses-2", "ses-3"):
            ts = np.zeros((t_len, p), dtype=np.float64)
            x = np.zeros(p)
            for t in range(t_len):
                x = 0.5 * x + l_mat @ rng.standard_normal(p)
                ts[t] = x
            items_c0.append({"subject": sub, "session": ses, **h1c.fit_causal_ar1_innovations(ts, dummy_trs=2, split_len=148)})

    summary = h1c.evaluate_counterfactual_stability({"C0": items_c0})
    assert summary["C0"]["self_minus_other_nll"] < -0.01
    assert summary["C0"]["self_wins_vs_other"] == 6
