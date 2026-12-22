"""Offline unit tests for P0-3a HNU1-A lightweight admission probe."""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from experiments.magi_hg_round import hnu1_admission_probe as h1a


def test_synthetic_itk_h5_composite_transform_ras_lps() -> None:
    tmp_h5 = Path(f"/tmp/test_itk_comp_{os.getpid()}.h5")
    try:
        # Build synthetic ITK CompositeTransform: Affine (shift +10mm in LPS x) + DispField (+2mm in LPS z)
        nx, ny, nz = 12, 12, 12
        origin = np.array([20.0, 20.0, -20.0], dtype=np.float64)
        spacing = np.array([4.0, 4.0, 4.0], dtype=np.float64)
        direction = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)
        disp = np.zeros((nz, ny, nx, 3), dtype=np.float32)
        disp[..., 0] = -1.5  # LPS dx
        disp[..., 2] = 2.25  # LPS dz

        with h5py.File(tmp_h5, "w") as f:
            tg = f.create_group("TransformGroup")
            g0 = tg.create_group("0")
            g0.create_dataset("TransformType", data=np.array([b"CompositeTransform_float_3_3"]))
            g1 = tg.create_group("1")
            g1.create_dataset("TransformType", data=np.array([b"DisplacementFieldTransform_float_3_3"]))
            fp1 = np.concatenate([[nx, ny, nz], origin, spacing, direction.ravel()])
            g1.create_dataset("TranformFixedParameters", data=fp1)
            g1.create_dataset("TranformParameters", data=disp.ravel())
            g2 = tg.create_group("2")
            g2.create_dataset("TransformType", data=np.array([b"AffineTransform_float_3_3"]))
            g2.create_dataset("TranformFixedParameters", data=np.zeros(3, dtype=np.float64))
            aff_p = np.concatenate([np.eye(3).ravel(), np.array([10.0, -4.0, 3.0])])
            g2.create_dataset("TranformParameters", data=aff_p.astype(np.float32))

        xfms = h1a.load_itk_h5_composite(tmp_h5)
        # Test RAS point (-10, 0, 5) -> LPS (10, 0, 5) -> Affine (+10, -4, +3) = LPS (20, -4, 8)
        # Note ijk in disp field: (-20+20)/4=0, (-4-20)/-4=6, (8+20)/4=7 (interior!) -> + (-1.5, 0, +2.25)
        # Final LPS = (18.5, -4.0, 10.25) -> RAS = (-18.5, 4.0, 10.25)
        pt_ras = np.array([[-10.0, 0.0, 5.0]])
        out = h1a.apply_itk_transforms_ras(pt_ras, xfms)
        expected = np.array([[-18.5, 4.0, 10.25]])
        assert float(np.max(np.abs(out - expected))) <= 1e-6
    finally:
        if tmp_h5.exists():
            tmp_h5.unlink()


def test_level2_temporal_causality_synthetic_4d_epi() -> None:
    rng = np.random.default_rng(42)
    nx, ny, nz, nt = 16, 16, 12, 30
    bold = np.zeros((nx, ny, nz, nt), dtype=np.float64)
    bold[4:12, 4:12, 3:9, :] = 1000.0 + rng.normal(scale=10.0, size=(8, 8, 6, nt))
    epi_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    atlas = np.zeros((nx, ny, nz), dtype=np.int32)
    atlas[4:12, 4:12, 3:9] = 1
    atlas[8:12, 4:12, 3:9] = 2

    xfms = [{"kind": "affine", "type": "AffineTransform", "center": np.zeros(3), "matrix": np.eye(3), "translation": np.zeros(3)}]
    rig = np.eye(4)
    ts0, stats = h1a.extract_schaefer_native_causal(bold, epi_aff, rig, xfms, atlas, epi_aff, min_voxels=5)
    assert stats["nonempty_parcels"] == 2

    bold_pert = bold.copy()
    bold_pert[..., 20:] += 1.0e5
    ts1, _ = h1a.extract_schaefer_native_causal(bold_pert, epi_aff, rig, xfms, atlas, epi_aff, min_voxels=5)
    assert float(np.max(np.abs(ts1[:20] - ts0[:20]))) == 0.0
