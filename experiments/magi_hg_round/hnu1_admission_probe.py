"""P0-3a HNU1-A lightweight streaming admission probe (zero model scoring).

Audits MNI152->T1w ITK CompositeTransform (.h5) geometry against fMRIPrep T1w
brain mask and space-T1w aparcaseg cortical GM, checks raw scanner-space EPI
to T1w alignment (before and after strictly causal t=0 rigid coregistration),
and measures Schaefer-100 parcel coverage, Level-2 temporal causality, and
MRIQC consistency across 2 HNU1 subjects x 2 sessions (one scan in /tmp at a
time, unlinked immediately in finally).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import urllib.request

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_fill_holes, gaussian_filter, map_coordinates
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = ROOT / "results/magi_hg/hnu1_admission_a_v1_results.json"

ATLAS_URL = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
    "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/"
    "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_1mm.nii.gz"
)
FCP_HOST = "https://fcp-indi.s3.amazonaws.com"
PROBE_SCANS = [
    ("sub-0025427", "ses-1"),
    ("sub-0025427", "ses-2"),
    ("sub-0025428", "ses-1"),
    ("sub-0025428", "ses-2"),
]


def ras_to_lps(pts_ras: np.ndarray) -> np.ndarray:
    out = np.asarray(pts_ras, dtype=np.float64).copy()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def lps_to_ras(pts_lps: np.ndarray) -> np.ndarray:
    return ras_to_lps(pts_lps)


def load_itk_h5_composite(h5_path: Path) -> list[dict]:
    """Load ITK CompositeTransform children in evaluation order (reverse group index)."""
    transforms: list[dict] = []
    with h5py.File(h5_path, "r") as f:
        tg = f["TransformGroup"]
        keys = sorted((int(k) for k in tg.keys() if k != "0"), reverse=True)
        for idx in keys:
            g = tg[str(idx)]
            ttype = g["TransformType"][0].decode("utf-8") if isinstance(g["TransformType"][0], bytes) else str(g["TransformType"][0])
            fp = np.asarray(g["TranformFixedParameters"][:], dtype=np.float64)
            params = np.asarray(g["TranformParameters"][:], dtype=np.float64)
            if ttype.startswith("AffineTransform"):
                transforms.append(
                    {
                        "kind": "affine",
                        "type": ttype,
                        "center": fp[:3].copy(),
                        "matrix": params[:9].reshape(3, 3).copy(),
                        "translation": params[9:12].copy(),
                    }
                )
            elif ttype.startswith("DisplacementFieldTransform"):
                size = np.round(fp[0:3]).astype(np.int64)
                origin = fp[3:6].copy()
                spacing = fp[6:9].copy()
                direction = fp[9:18].reshape(3, 3).copy()
                nx, ny, nz = int(size[0]), int(size[1]), int(size[2])
                if params.size != nx * ny * nz * 3:
                    raise ValueError(f"DisplacementField size mismatch: {params.size} vs {nx}x{ny}x{nz}x3")
                # ITK HDF5 stores (nz, ny, nx, 3) in C order
                field_zyx = params.reshape(nz, ny, nx, 3).astype(np.float32, copy=False)
                transforms.append(
                    {
                        "kind": "disp",
                        "type": ttype,
                        "size": size,
                        "origin": origin,
                        "spacing": spacing,
                        "direction": direction,
                        "field_zyx": field_zyx,
                    }
                )
            else:
                raise ValueError(f"Unsupported ITK transform type in {h5_path.name}: {ttype}")
    return transforms


def apply_itk_transforms_ras(pts_ras: np.ndarray, transforms: list[dict]) -> np.ndarray:
    """Map physical RAS coordinates forward through composite ITK transform."""
    pts = ras_to_lps(np.asarray(pts_ras, dtype=np.float64))
    for tf in transforms:
        if tf["kind"] == "affine":
            c = tf["center"]
            pts = ((pts - c[None, :]) @ tf["matrix"].T) + c[None, :] + tf["translation"][None, :]
        elif tf["kind"] == "disp":
            # p_lps = origin + direction @ (spacing * ijk_xyz) => ijk_xyz = (direction.T @ (p - origin)) / spacing
            rel = pts - tf["origin"][None, :]
            ijk_xyz = (rel @ tf["direction"]) / tf["spacing"][None, :]
            coords_zyx = np.vstack([ijk_xyz[:, 2], ijk_xyz[:, 1], ijk_xyz[:, 0]])
            field = tf["field_zyx"]
            dx = map_coordinates(field[..., 0], coords_zyx, order=1, mode="constant", cval=0.0)
            dy = map_coordinates(field[..., 1], coords_zyx, order=1, mode="constant", cval=0.0)
            dz = map_coordinates(field[..., 2], coords_zyx, order=1, mode="constant", cval=0.0)
            pts = pts + np.column_stack([dx, dy, dz])
        else:
            raise ValueError(f"Unknown transform kind: {tf['kind']}")
    return lps_to_ras(pts)


def rigid_matrix_6dof(params: np.ndarray) -> np.ndarray:
    """Build 4x4 RAS rigid matrix [tx, ty, tz, rx, ry, rz] (mm, radians)."""
    tx, ty, tz, rx, ry, rz = [float(v) for v in params]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rz_m @ ry_m @ rx_m
    out[:3, 3] = [tx, ty, tz]
    return out


def causal_epi_brain_mask(vol0: np.ndarray) -> np.ndarray:
    """Strictly t=0 single-volume heuristic brain mask on raw EPI."""
    v = np.maximum(np.asarray(vol0, dtype=np.float64), 0.0)
    nz = v[v > 0]
    if nz.size == 0:
        return np.zeros_like(v, dtype=bool)
    thr = 0.25 * float(np.quantile(nz, 0.90))
    m = binary_fill_holes(v >= thr)
    return m


def fit_causal_rigid_epi_to_t1_mask(
    epi_vol0: np.ndarray,
    epi_affine: np.ndarray,
    t1_mask_data: np.ndarray,
    t1_affine: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Fit 6-DOF rigid transform mapping EPI world coords -> T1w world coords maximizing soft NMI/Dice."""
    epi_m = causal_epi_brain_mask(epi_vol0).astype(np.float64)
    t1_m = (t1_mask_data > 0).astype(np.float64)
    # Smooth target mask slightly so gradient/Powell sees smooth overlap basin even at 40mm offset
    t1_smooth = gaussian_filter(t1_m, sigma=1.5)
    t1_inv = np.linalg.inv(t1_affine)

    # Initial world centroid shift between T1 mask and EPI mask
    ijk_e = np.argwhere(epi_m > 0.5)
    ijk_t = np.argwhere(t1_m > 0.5)
    cen_e = (epi_affine @ np.array([*ijk_e.mean(axis=0), 1.0]))[:3]
    cen_t = (t1_affine @ np.array([*ijk_t.mean(axis=0), 1.0]))[:3]
    init_shift = cen_t - cen_e

    # Subsample EPI grid for fast optimization
    ii, jj, kk = np.meshgrid(
        np.arange(0, epi_m.shape[0], 2),
        np.arange(0, epi_m.shape[1], 2),
        np.arange(0, epi_m.shape[2], 2),
        indexing="ij",
    )
    pts_epi_vox = np.column_stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)])
    pts_epi_world = (epi_affine @ pts_epi_vox.T).T[:, :3]
    epi_vals = epi_m[ii.ravel(), jj.ravel(), kk.ravel()]

    def eval_dice(p_vec: np.ndarray, smooth: bool) -> float:
        rig = rigid_matrix_6dof(p_vec)
        pts_t1_w = (pts_epi_world @ rig[:3, :3].T) + rig[:3, 3][None, :]
        pts_t1_ijk = (pts_t1_w @ t1_inv[:3, :3].T) + t1_inv[:3, 3][None, :]
        src = t1_smooth if smooth else t1_m
        sampled = map_coordinates(src, [pts_t1_ijk[:, 0], pts_t1_ijk[:, 1], pts_t1_ijk[:, 2]], order=1 if smooth else 0, mode="constant", cval=0.0)
        inter = float(np.sum(epi_vals * sampled))
        denom = float(np.sum(epi_vals) + np.sum(sampled))
        return (2.0 * inter / denom) if denom > 1e-12 else 0.0

    dice_before = eval_dice(np.zeros(6, dtype=np.float64), smooth=False)
    res0 = minimize(lambda p: -eval_dice(p, True), x0=np.zeros(6), method="Powell", options={"maxiter": 250, "ftol": 1e-4})
    res1 = minimize(lambda p: -eval_dice(p, True), x0=np.array([*init_shift, 0.0, 0.0, 0.0]), method="Powell", options={"maxiter": 250, "ftol": 1e-4})
    best_p = res0.x if (-res0.fun >= -res1.fun) else res1.x
    dice_after = eval_dice(best_p, smooth=False)
    return rigid_matrix_6dof(best_p), float(dice_before), float(dice_after)


def extract_schaefer_native_causal(
    bold_4d: np.ndarray,
    epi_affine: np.ndarray,
    epi_to_t1_rigid: np.ndarray,
    xfm_mni_to_t1: list[dict],
    atlas_data: np.ndarray,
    atlas_affine: np.ndarray,
    t1_mask_img: nib.Nifti1Image | None = None,
    aparc_img: nib.Nifti1Image | None = None,
    min_voxels: int = 5,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Map EPI voxel grid -> T1w -> MNI152 Schaefer-100 and extract causal parcel mean matrix (T, 100)."""
    nx, ny, nz, nt = bold_4d.shape
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    vox_h = np.column_stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size, dtype=np.float64)])
    pts_epi_w = (vox_h @ epi_affine.T)[:, :3]
    pts_t1_w = (pts_epi_w @ epi_to_t1_rigid[:3, :3].T) + epi_to_t1_rigid[:3, 3][None, :]
    pts_mni_w = apply_itk_transforms_ras(pts_t1_w, xfm_mni_to_t1)

    atlas_inv = np.linalg.inv(atlas_affine)
    ijk_atlas = (pts_mni_w @ atlas_inv[:3, :3].T) + atlas_inv[:3, 3][None, :]
    labels_flat = np.rint(
        map_coordinates(atlas_data, [ijk_atlas[:, 0], ijk_atlas[:, 1], ijk_atlas[:, 2]], order=0, mode="constant", cval=0.0)
    ).astype(np.int32)

    # Optional spatial audit in EPI grid against T1 mask and FreeSurfer cortical aparcaseg
    t1_overlap_stats: dict[str, float | int] = {}
    if aparc_img is not None:
        ap_inv = np.linalg.inv(aparc_img.affine)
        ap_ijk = (pts_t1_w @ ap_inv[:3, :3].T) + ap_inv[:3, 3][None, :]
        ap_vals = np.rint(
            map_coordinates(aparc_img.get_fdata(), [ap_ijk[:, 0], ap_ijk[:, 1], ap_ijk[:, 2]], order=0, mode="constant", cval=0.0)
        ).astype(np.int32)
        ap_cortex = ((ap_vals >= 1000) & (ap_vals < 3000))
        sch_nz = labels_flat > 0
        inter = int(np.sum(ap_cortex & sch_nz))
        union = int(np.sum(ap_cortex | sch_nz))
        t1_overlap_stats["schaefer_vs_aparcaseg_cortex_dice"] = float(2.0 * inter / (np.sum(ap_cortex) + np.sum(sch_nz))) if (np.sum(ap_cortex) + np.sum(sch_nz)) > 0 else 0.0
        t1_overlap_stats["schaefer_vs_aparcaseg_cortex_jaccard"] = float(inter / union) if union > 0 else 0.0
        t1_overlap_stats["schaefer_voxels_in_epi_grid"] = int(np.sum(sch_nz))
        t1_overlap_stats["aparcaseg_cortex_voxels_in_epi_grid"] = int(np.sum(ap_cortex))
    if t1_mask_img is not None:
        tm_inv = np.linalg.inv(t1_mask_img.affine)
        tm_ijk = (pts_t1_w @ tm_inv[:3, :3].T) + tm_inv[:3, 3][None, :]
        tm_vals = map_coordinates(t1_mask_img.get_fdata(), [tm_ijk[:, 0], tm_ijk[:, 1], tm_ijk[:, 2]], order=0, mode="constant", cval=0.0) > 0.5
        epi_m0 = causal_epi_brain_mask(bold_4d[..., 0]).ravel()
        inter_m = int(np.sum(tm_vals & epi_m0))
        denom_m = int(np.sum(tm_vals) + np.sum(epi_m0))
        t1_overlap_stats["epi0_vs_t1mask_dice"] = float(2.0 * inter_m / denom_m) if denom_m > 0 else 0.0

    flat_bold = bold_4d.reshape(-1, nt).astype(np.float64, copy=False)  # (N_vox, T)
    ts = np.zeros((nt, 100), dtype=np.float64)
    vox_counts = np.zeros(100, dtype=np.int64)
    for pid in range(1, 101):
        mask = labels_flat == pid
        cnt = int(np.sum(mask))
        vox_counts[pid - 1] = cnt
        if cnt > 0:
            ts[:, pid - 1] = np.mean(flat_bold[mask], axis=0)

    nonzero_var = np.std(ts, axis=0) > 1e-9
    covered = int(np.sum((vox_counts >= int(min_voxels)) & nonzero_var))
    nonempty = int(np.sum(vox_counts > 0))
    return ts, {
        **t1_overlap_stats,
        "covered_parcels_ge5vox": covered,
        "nonempty_parcels": nonempty,
        "min_parcel_voxels": int(np.min(vox_counts)),
        "median_parcel_voxels": float(np.median(vox_counts)),
    }


def causal_qc_metrics(bold_4d: np.ndarray, ts: np.ndarray) -> dict[str, float]:
    """Compute strictly causal scan QC summaries (post-frame-1 tSNR, parcel DVARS-like diff, and global corr)."""
    brain_m = causal_epi_brain_mask(bold_4d[..., 0])
    v_brain = bold_4d[brain_m]  # (N_b, T)
    t_mean = np.mean(v_brain[:, 1:], axis=1)
    t_sd = np.std(v_brain[:, 1:], axis=1, ddof=1)
    valid = t_sd > 1e-9
    tsnr_med = float(np.median(t_mean[valid] / t_sd[valid])) if np.any(valid) else 0.0

    # Causal DVARS on parcel timeseries (normalized temporal diff RMS)
    diffs = np.diff(ts[1:], axis=0)
    sd_p = np.maximum(np.std(ts[1:], axis=0, ddof=1), 1e-6)
    std_dvars_causal = float(np.mean(np.sqrt(np.mean(np.square(diffs / sd_p[None, :]), axis=1))))
    return {
        "causal_tsnr_median_post_t0": tsnr_med,
        "causal_parcel_dvars_mean": std_dvars_causal,
    }


def _download_with_receipt(url: str, dst: Path) -> dict:
    urllib.request.urlretrieve(url, dst)
    raw = dst.read_bytes()
    return {"url": url, "bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def run_probe(output_path: Path = DEFAULT_OUTPUT_PATH) -> dict:
    """Stream 2 HNU1 subjects x 2 sessions through /tmp (unlink in finally) and verify Level-2 causality & coverage."""
    started = datetime.now(timezone.utc).isoformat()
    tmp_dir = Path("/tmp")
    atlas_tmp = tmp_dir / f"hnu1_schaefer100_1mm_{os.getpid()}.nii.gz"
    receipts: list[dict] = []
    scan_rows: list[dict] = []

    try:
        r_atlas = _download_with_receipt(ATLAS_URL, atlas_tmp)
        receipts.append({"role": "atlas", **r_atlas})
        atlas_img = nib.load(atlas_tmp)
        atlas_data = atlas_img.get_fdata()
        atlas_affine = atlas_img.affine.copy()

        xfm_cache_info: dict[str, dict] = {}
        for sub in ("sub-0025427", "sub-0025428"):
            xfm_tmp = tmp_dir / f"hnu1_{sub}_xfm_{os.getpid()}.h5"
            t1_mask_tmp = tmp_dir / f"hnu1_{sub}_t1mask_{os.getpid()}.nii.gz"
            try:
                xfm_url = f"{FCP_HOST}/data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/anat/{sub}_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5"
                mask_url = f"{FCP_HOST}/data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/anat/{sub}_desc-brain_mask.nii.gz"
                receipts.append({"role": f"{sub}_xfm_h5", **_download_with_receipt(xfm_url, xfm_tmp)})
                receipts.append({"role": f"{sub}_t1_mask", **_download_with_receipt(mask_url, t1_mask_tmp)})
                xfms = load_itk_h5_composite(xfm_tmp)
                t1_mask_img = nib.load(t1_mask_tmp)
                t1_mask_data = t1_mask_img.get_fdata()
                t1_mask_affine = t1_mask_img.affine.copy()

                # Direct MNI brain mask -> T1w brain mask warp audit (independent of EPI!)
                nx_t, ny_t, nz_t = t1_mask_data.shape
                i1, j1, k1 = np.meshgrid(np.arange(0, nx_t, 2), np.arange(0, ny_t, 2), np.arange(0, nz_t, 2), indexing="ij")
                p_t1 = (np.column_stack([i1.ravel(), j1.ravel(), k1.ravel(), np.ones(i1.size)]) @ t1_mask_affine.T)[:, :3]
                p_mni = apply_itk_transforms_ras(p_t1, xfms)
                ai = np.linalg.inv(atlas_affine)
                p_aijk = (p_mni @ ai[:3, :3].T) + ai[:3, 3][None, :]
                sch_in_t1 = map_coordinates(atlas_data, [p_aijk[:, 0], p_aijk[:, 1], p_aijk[:, 2]], order=0, mode="constant", cval=0.0) > 0
                t1_sub = t1_mask_data[0:nx_t:2, 0:ny_t:2, 0:nz_t:2].ravel() > 0.5
                schaefer_inside_t1_frac = float(np.sum(sch_in_t1 & t1_sub) / max(np.sum(sch_in_t1), 1))
                xfm_cache_info[sub] = {"schaefer_inside_t1_brain_frac": schaefer_inside_t1_frac}

                for ses in ("ses-1", "ses-2"):
                    t0 = time.perf_counter()
                    bold_tmp = tmp_dir / f"hnu1_{sub}_{ses}_bold_{os.getpid()}.nii.gz"
                    aparc_tmp = tmp_dir / f"hnu1_{sub}_{ses}_aparc_{os.getpid()}.nii.gz"
                    mriqc_tmp = tmp_dir / f"hnu1_{sub}_{ses}_mriqc_{os.getpid()}.json"
                    try:
                        bold_url = f"{FCP_HOST}/data/Projects/CORR/RawDataBIDS/HNU_1/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_bold.nii.gz"
                        aparc_url = f"{FCP_HOST}/data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_space-T1w_desc-aparcaseg_dseg.nii.gz"
                        mriqc_url = f"{FCP_HOST}/data/Projects/CORR/Outputs/mriqc/mriqc/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_bold.json"

                        receipts.append({"role": f"{sub}_{ses}_bold", **_download_with_receipt(bold_url, bold_tmp)})
                        receipts.append({"role": f"{sub}_{ses}_aparc", **_download_with_receipt(aparc_url, aparc_tmp)})
                        receipts.append({"role": f"{sub}_{ses}_mriqc", **_download_with_receipt(mriqc_url, mriqc_tmp)})

                        bold_img = nib.load(bold_tmp)
                        bold_4d = bold_img.get_fdata()
                        epi_affine = bold_img.affine.copy()
                        aparc_img = nib.load(aparc_tmp)
                        mriqc = json.loads(mriqc_tmp.read_text(encoding="utf-8"))

                        rig, dice_before, dice_after = fit_causal_rigid_epi_to_t1_mask(
                            bold_4d[..., 0], epi_affine, t1_mask_data, t1_mask_affine
                        )
                        rig_tx_norm_mm = float(np.linalg.norm(rig[:3, 3]))

                        ts_orig, cov_stats = extract_schaefer_native_causal(
                            bold_4d, epi_affine, rig, xfms, atlas_data, atlas_affine,
                            t1_mask_img=t1_mask_img, aparc_img=aparc_img,
                        )
                        qc_causal = causal_qc_metrics(bold_4d, ts_orig)

                        # Level-2 Causality Check: inject +1e5 at t=200 and verify frames <200 have 0.0 diff
                        bold_pert = bold_4d.copy()
                        bold_pert[..., 200:] += 1.0e5
                        rig_p, _, _ = fit_causal_rigid_epi_to_t1_mask(
                            bold_pert[..., 0], epi_affine, t1_mask_data, t1_mask_affine
                        )
                        ts_pert, _ = extract_schaefer_native_causal(
                            bold_pert, epi_affine, rig_p, xfms, atlas_data, atlas_affine
                        )
                        causality_leak_max = float(np.max(np.abs(ts_pert[:200] - ts_orig[:200])))

                        scan_rows.append(
                            {
                                "subject": sub,
                                "session": ses,
                                "shape": list(bold_4d.shape),
                                "schaefer_inside_t1_brain_frac": schaefer_inside_t1_frac,
                                "epi0_vs_t1mask_dice_before_rigid": dice_before,
                                "epi0_vs_t1mask_dice_after_rigid": dice_after,
                                "causal_rigid_shift_norm_mm": rig_tx_norm_mm,
                                "level2_future_impulse_max_leak_pre200": causality_leak_max,
                                **cov_stats,
                                **qc_causal,
                                "mriqc": {
                                    "fd_mean": float(mriqc["fd_mean"]),
                                    "fd_perc": float(mriqc["fd_perc"]),
                                    "tsnr": float(mriqc["tsnr"]),
                                    "dvars_std": float(mriqc["dvars_std"]),
                                    "dummy_trs": int(mriqc["dummy_trs"]),
                                },
                                "elapsed_s": float(time.perf_counter() - t0),
                            }
                        )
                        print(
                            f"[HNU1-A] {sub} {ses}: parcels={cov_stats['covered_parcels_ge5vox']}/100, "
                            f"dice={dice_before:.3f}->{dice_after:.3f}, aparc_cortex_dice={cov_stats['schaefer_vs_aparcaseg_cortex_dice']:.3f}, "
                            f"leak={causality_leak_max:.1e}",
                            flush=True,
                        )
                    finally:
                        for p in (bold_tmp, aparc_tmp, mriqc_tmp):
                            if p.exists():
                                p.unlink()
            finally:
                for p in (xfm_tmp, t1_mask_tmp):
                    if p.exists():
                        p.unlink()
    finally:
        if atlas_tmp.exists():
            atlas_tmp.unlink()

    all_cov = all(r["covered_parcels_ge5vox"] >= 95 for r in scan_rows)
    all_dice = all(r["epi0_vs_t1mask_dice_after_rigid"] >= 0.70 for r in scan_rows)
    all_cortex = all(r["schaefer_vs_aparcaseg_cortex_dice"] >= 0.50 for r in scan_rows)
    all_causal = all(r["level2_future_impulse_max_leak_pre200"] == 0.0 for r in scan_rows)
    verdict = "GO_HNU1_B_C" if (all_cov and all_dice and all_cortex and all_causal) else "HOLD"

    out = {
        "schema": "magi_hg.hnu1_admission_a.results.v1",
        "scored": False,
        "retrospective": True,
        "promotion": "none",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_streamed_bytes": int(sum(r["bytes"] for r in receipts)),
        "receipts": receipts,
        "gates": {
            "all_scans_covered_ge95_of_100": all_cov,
            "all_scans_epi0_t1_dice_ge_0p70": all_dice,
            "all_scans_aparc_cortex_dice_ge_0p50": all_cortex,
            "all_scans_level2_zero_leak": all_causal,
        },
        "admission_verdict": verdict,
        "scans": scan_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-summary", action="store_true")
    args = parser.parse_args()
    res = run_probe()
    print(f"[HNU1-A] verdict={res['admission_verdict']}, bytes={res['total_streamed_bytes']}", flush=True)


if __name__ == "__main__":
    main()
