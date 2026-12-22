"""P0-C HNU1-B/C dev-subset registration counterfactual & causality audit (zero full-cohort scoring)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from . import hnu1_admission_probe as h1a

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = ROOT / "results/magi_hg/hnu1_counterfactual_bc_v1_results.json"

DEV_SUBJECTS = ("sub-0025427", "sub-0025428", "sub-0025429", "sub-0025430")
DEV_SESSIONS = ("ses-1", "ses-2", "ses-3")


def ras_affine_to_lps(affine_ras: np.ndarray) -> np.ndarray:
    """Convert 4x4 RAS->RAS rigid/affine matrix to ITK LPS->LPS matrix: D @ M @ D."""
    d = np.diag([-1.0, -1.0, 1.0, 1.0])
    return d @ np.asarray(affine_ras, dtype=np.float64) @ d


def extract_schaefer_via_simpleitk(
    bold_path: Path,
    atlas_path: Path,
    h5_path: Path,
    epi_to_t1_rigid_ras: np.ndarray,
    bold_4d: np.ndarray,
    min_voxels: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Resample Schaefer-100 MNI atlas to native EPI grid via official ITK C++ SimpleITK engine."""
    import SimpleITK as sitk

    sitk_bold = sitk.ReadImage(str(bold_path))
    # Extract 3D t=0 reference grid (preserves exact NIfTI qform/sform origin, spacing, direction in LPS)
    size4 = list(sitk_bold.GetSize())
    epi0_sitk = sitk.Extract(sitk_bold, [size4[0], size4[1], size4[2], 0], [0, 0, 0, 0])
    atlas_sitk = sitk.ReadImage(str(atlas_path), sitk.sitkInt32)

    sitk_h5 = sitk.ReadTransform(str(h5_path))
    rig_lps = ras_affine_to_lps(epi_to_t1_rigid_ras)
    sitk_rig = sitk.AffineTransform(3)
    sitk_rig.SetMatrix(rig_lps[:3, :3].ravel().tolist())
    sitk_rig.SetTranslation(rig_lps[:3, 3].tolist())

    # CompositeTransform evaluates in reverse AddTransform order: sitk_h5(sitk_rig(p_epi_lps))
    comp = sitk.CompositeTransform(3)
    comp.AddTransform(sitk_h5)
    comp.AddTransform(sitk_rig)

    resampled = sitk.Resample(
        atlas_sitk,
        epi0_sitk,
        comp,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkInt32,
    )
    # GetArrayFromImage returns (nz, ny, nx); transpose to nibabel (nx, ny, nz)
    labels_xyz = np.transpose(sitk.GetArrayFromImage(resampled), (2, 1, 0)).astype(np.int32, copy=True)
    del sitk_bold, epi0_sitk, atlas_sitk, sitk_h5, comp, resampled
    labels_flat = labels_xyz.ravel()

    nt = bold_4d.shape[3]
    flat_bold = bold_4d.reshape(-1, nt)
    ts = np.zeros((nt, 100), dtype=np.float64)
    vox_counts = np.zeros(100, dtype=np.int64)
    for pid in range(1, 101):
        mask = labels_flat == pid
        cnt = int(np.sum(mask))
        vox_counts[pid - 1] = cnt
        if cnt > 0:
            ts[:, pid - 1] = np.mean(flat_bold[mask], axis=0, dtype=np.float64)
    covered = int(np.sum((vox_counts >= int(min_voxels)) & (np.std(ts, axis=0) > 1e-9)))
    return ts, labels_flat, {
        "covered_parcels_ge5vox": covered,
        "nonempty_parcels": int(np.sum(vox_counts > 0)),
        "min_parcel_voxels": int(np.min(vox_counts)),
        "median_parcel_voxels": float(np.median(vox_counts)),
    }


def extract_schaefer_labels_numpy(
    epi_shape: tuple[int, int, int],
    epi_affine: np.ndarray,
    epi_to_t1_rigid: np.ndarray,
    xfm_mni_to_t1: list[dict],
    atlas_data: np.ndarray,
    atlas_affine: np.ndarray,
) -> np.ndarray:
    """Map native EPI grid to MNI Schaefer-100 labels using pure NumPy/SciPy ITK composite."""
    nx, ny, nz = epi_shape
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    vox_h = np.column_stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size, dtype=np.float64)])
    pts_epi_w = (vox_h @ epi_affine.T)[:, :3]
    pts_t1_w = (pts_epi_w @ epi_to_t1_rigid[:3, :3].T) + epi_to_t1_rigid[:3, 3][None, :]
    pts_mni_w = h1a.apply_itk_transforms_ras(pts_t1_w, xfm_mni_to_t1)
    atlas_inv = np.linalg.inv(atlas_affine)
    ijk_atlas = (pts_mni_w @ atlas_inv[:3, :3].T) + atlas_inv[:3, 3][None, :]
    return np.rint(
        map_coordinates(atlas_data, [ijk_atlas[:, 0], ijk_atlas[:, 1], ijk_atlas[:, 2]], order=0, mode="constant", cval=0.0)
    ).astype(np.int32)


def extract_aparcaseg_cortical_ts(
    bold_4d: np.ndarray,
    epi_affine: np.ndarray,
    epi_to_t1_rigid: np.ndarray,
    aparc_img: nib.Nifti1Image,
    cortical_ids: list[int] | None = None,
) -> tuple[np.ndarray, dict[int, int]]:
    """Extract fMRIPrep FreeSurfer cortical DK atlas parcel timeseries in native EPI grid."""
    nx, ny, nz, nt = bold_4d.shape
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    vox_h = np.column_stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size, dtype=np.float64)])
    pts_epi_w = (vox_h @ epi_affine.T)[:, :3]
    pts_t1_w = (pts_epi_w @ epi_to_t1_rigid[:3, :3].T) + epi_to_t1_rigid[:3, 3][None, :]
    ap_inv = np.linalg.inv(aparc_img.affine)
    ap_ijk = (pts_t1_w @ ap_inv[:3, :3].T) + ap_inv[:3, 3][None, :]
    ap_vals = np.rint(
        map_coordinates(aparc_img.get_fdata(), [ap_ijk[:, 0], ap_ijk[:, 1], ap_ijk[:, 2]], order=0, mode="constant", cval=0.0)
    ).astype(np.int32)

    if cortical_ids is None:
        cortical_ids = [i for i in range(1001, 1036) if i != 1004] + [i for i in range(2001, 2036) if i != 2004]
    flat_bold = bold_4d.reshape(-1, nt).astype(np.float64, copy=False)
    ts = np.zeros((nt, len(cortical_ids)), dtype=np.float64)
    counts: dict[int, int] = {}
    for col, pid in enumerate(cortical_ids):
        mask = ap_vals == pid
        cnt = int(np.sum(mask))
        counts[int(pid)] = cnt
        if cnt > 0:
            ts[:, col] = np.mean(flat_bold[mask], axis=0)
    return ts, counts


def _cov_to_corr_shrink(cov: np.ndarray, shrink: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    c_sym = 0.5 * (cov + cov.T)
    d = np.sqrt(np.maximum(np.diag(c_sym), 1e-8))
    corr = c_sym / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    p = corr.shape[0]
    corr_s = (1.0 - float(shrink)) * corr + float(shrink) * np.eye(p, dtype=np.float64)
    corr_s = 0.5 * (corr_s + corr_s.T)
    np.fill_diagonal(corr_s, 1.0)
    return corr_s, d


def fit_causal_ar1_innovations(ts_raw: np.ndarray, dummy_trs: int = 2, split_len: int = 148, shrink: float = 0.25) -> dict:
    """Strictly causal within-scan standardization, diag AR(1), and prefix/full correlation matrices."""
    ts_clean = np.asarray(ts_raw[int(dummy_trs) :], dtype=np.float64)
    mu = np.mean(ts_clean[:split_len], axis=0)
    sd = np.maximum(np.std(ts_clean[:split_len], axis=0, ddof=1), 1e-6)
    z = (ts_clean - mu[None, :]) / sd[None, :]
    z_pre = z[:split_len]
    z_eval = z[split_len:]

    # Diagonal AR(1) fit strictly on z_pre
    x_pre = z_pre[:-1]
    y_pre = z_pre[1:]
    num = np.sum(x_pre * y_pre, axis=0)
    den = np.sum(x_pre * x_pre, axis=0) + 1e-3
    a_diag = np.clip(num / den, -0.98, 0.98)

    e_pre = y_pre - x_pre * a_diag[None, :]
    e_eval = z_eval - z[split_len - 1 : -1] * a_diag[None, :]
    e_all = z[1:] - z[:-1] * a_diag[None, :]

    cov_pre = np.cov(e_pre, rowvar=False, ddof=1)
    cov_all = np.cov(e_all, rowvar=False, ddof=1)
    r_pre, s_pre = _cov_to_corr_shrink(cov_pre, shrink=shrink)
    r_all, _ = _cov_to_corr_shrink(cov_all, shrink=shrink)
    return {
        "r_pre": r_pre,
        "s_pre": s_pre,
        "r_hist": r_all,
        "e_eval": e_eval,
    }


def _gaussian_innov_nll(e_eval: np.ndarray, cov: np.ndarray) -> float:
    p = e_eval.shape[1]
    c_sym = 0.5 * (cov + cov.T) + 1e-8 * np.eye(p, dtype=np.float64)
    chol = np.linalg.cholesky(c_sym)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    white = np.linalg.solve(chol, e_eval.T)
    quad_mean = float(np.mean(np.sum(np.square(white), axis=0)))
    return 0.5 * (float(np.log(2.0 * np.pi)) + (logdet + quad_mean) / float(p))


def evaluate_counterfactual_stability(scan_innov_by_cf: dict[str, list[dict]]) -> dict[str, dict]:
    """Evaluate leave-one-session-out correlation alignment & self-vs-other NLL for each counterfactual."""
    summary: dict[str, dict] = {}
    for cf_name, items in scan_innov_by_cf.items():
        if not items:
            continue
        p = items[0]["r_pre"].shape[0]
        tri = np.triu_indices(p, k=1)
        self_corrs, other_corrs = [], []
        self_nlls, other_nlls, today_nlls = [], [], []
        self_wins = 0

        for idx, tgt in enumerate(items):
            sub_t = tgt["subject"]
            r_pre = tgt["r_pre"]
            s_pre = tgt["s_pre"]
            e_eval = tgt["e_eval"]

            same_sub = [x["r_hist"] for j, x in enumerate(items) if j != idx and x["subject"] == sub_t]
            diff_subs: dict[str, list[np.ndarray]] = {}
            for x in items:
                if x["subject"] != sub_t:
                    diff_subs.setdefault(x["subject"], []).append(x["r_hist"])

            r_self = np.mean(np.stack(same_sub, axis=0), axis=0)
            r_others = [np.mean(np.stack(mats, axis=0), axis=0) for mats in diff_subs.values()]

            v_tgt = r_pre[tri]
            self_corrs.append(float(np.corrcoef(v_tgt, r_self[tri])[0, 1]))
            other_corrs.append(float(np.mean([np.corrcoef(v_tgt, ro[tri])[0, 1] for ro in r_others])))

            nll_today = _gaussian_innov_nll(e_eval, np.outer(s_pre, s_pre) * r_pre)
            r_mix_self = 0.5 * r_pre + 0.5 * r_self
            nll_self = _gaussian_innov_nll(e_eval, np.outer(s_pre, s_pre) * r_mix_self)
            nll_oth = float(
                np.mean([_gaussian_innov_nll(e_eval, np.outer(s_pre, s_pre) * (0.5 * r_pre + 0.5 * ro)) for ro in r_others])
            )

            today_nlls.append(nll_today)
            self_nlls.append(nll_self)
            other_nlls.append(nll_oth)
            if nll_self < nll_oth:
                self_wins += 1

        summary[cf_name] = {
            "n_scans": len(items),
            "n_parcels": int(p),
            "corr_similarity_self_mean": float(np.mean(self_corrs)),
            "corr_similarity_other_mean": float(np.mean(other_corrs)),
            "nll_today_only_mean": float(np.mean(today_nlls)),
            "nll_self_hist_mean": float(np.mean(self_nlls)),
            "nll_other_hist_mean": float(np.mean(other_nlls)),
            "self_minus_other_nll": float(np.mean(np.array(self_nlls) - np.array(other_nlls))),
            "self_wins_vs_other": int(self_wins),
        }
    return summary


def run_counterfactual_audit(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    subjects: tuple[str, ...] = DEV_SUBJECTS,
    sessions: tuple[str, ...] = DEV_SESSIONS,
) -> dict:
    """Stream HNU1 dev subset one scan at a time and evaluate 5 registration counterfactuals."""
    started = datetime.now(timezone.utc).isoformat()
    tmp_dir = Path("/tmp")
    atlas_tmp = tmp_dir / f"hnu1_cf_atlas_{os.getpid()}.nii.gz"
    receipts: list[dict] = []
    scan_rows: list[dict] = []
    raw_cf_series: dict[str, list[dict]] = {
        "C0_numpy_rigid": [],
        "C1_simpleitk_rigid": [],
        "C2_no_rigid": [],
        "C3_perturbed": [],
        "C4_fmriprep_aparcaseg": [],
    }
    aparc_all_counts: list[dict[int, int]] = []
    aparc_raw_ts: list[tuple[str, str, np.ndarray, dict[int, int]]] = []

    # Controlled rigid perturbation: 2.0mm shift norm & 2.0deg rotation norm
    pert_deg = 2.0 / np.sqrt(3.0)
    pert_mm = 2.0 / np.sqrt(3.0)
    pert_mat = h1a.rigid_matrix_6dof(
        np.array([pert_mm, pert_mm, pert_mm, np.deg2rad(pert_deg), np.deg2rad(pert_deg), np.deg2rad(pert_deg)])
    )
    dk_ids = [i for i in range(1001, 1036) if i != 1004] + [i for i in range(2001, 2036) if i != 2004]

    try:
        r_atlas = h1a._download_with_receipt(h1a.ATLAS_URL, atlas_tmp)
        receipts.append({"role": "atlas", **r_atlas})
        atlas_img = nib.load(atlas_tmp)
        atlas_data = np.asarray(atlas_img.dataobj, dtype=np.int16)
        atlas_affine = atlas_img.affine.copy()

        for sub in subjects:
            xfm_tmp = tmp_dir / f"hnu1_cf_{sub}_xfm_{os.getpid()}.h5"
            t1_mask_tmp = tmp_dir / f"hnu1_cf_{sub}_t1mask_{os.getpid()}.nii.gz"
            xfms = None
            t1_mask_img = None
            t1_mask_data = None
            try:
                xfm_url = f"{h1a.FCP_HOST}/data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/anat/{sub}_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5"
                mask_url = f"{h1a.FCP_HOST}/data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/anat/{sub}_desc-brain_mask.nii.gz"
                receipts.append({"role": f"{sub}_xfm_h5", **h1a._download_with_receipt(xfm_url, xfm_tmp)})
                receipts.append({"role": f"{sub}_t1_mask", **h1a._download_with_receipt(mask_url, t1_mask_tmp)})
                xfms = h1a.load_itk_h5_composite(xfm_tmp)
                t1_mask_img = nib.load(t1_mask_tmp)
                t1_mask_data = np.asarray(t1_mask_img.dataobj, dtype=np.uint8)
                t1_mask_affine = t1_mask_img.affine.copy()

                for ses in sessions:
                    t0 = time.perf_counter()
                    bold_tmp = tmp_dir / f"hnu1_cf_{sub}_{ses}_bold_{os.getpid()}.nii.gz"
                    aparc_tmp = tmp_dir / f"hnu1_cf_{sub}_{ses}_aparc_{os.getpid()}.nii.gz"
                    mriqc_tmp = tmp_dir / f"hnu1_cf_{sub}_{ses}_mriqc_{os.getpid()}.json"
                    bold_img = None
                    bold_4d = None
                    aparc_img = None
                    lbl_c0 = None
                    lbl_c1 = None
                    try:
                        bold_url = f"{h1a.FCP_HOST}/data/Projects/CORR/RawDataBIDS/HNU_1/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_bold.nii.gz"
                        aparc_url = f"{h1a.FCP_HOST}/data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_space-T1w_desc-aparcaseg_dseg.nii.gz"
                        mriqc_url = f"{h1a.FCP_HOST}/data/Projects/CORR/Outputs/mriqc/mriqc/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_bold.json"
                        receipts.append({"role": f"{sub}_{ses}_bold", **h1a._download_with_receipt(bold_url, bold_tmp)})
                        receipts.append({"role": f"{sub}_{ses}_aparc", **h1a._download_with_receipt(aparc_url, aparc_tmp)})
                        receipts.append({"role": f"{sub}_{ses}_mriqc", **h1a._download_with_receipt(mriqc_url, mriqc_tmp)})

                        bold_img = nib.load(bold_tmp)
                        bold_4d = np.asarray(bold_img.dataobj, dtype=np.float32)
                        epi_affine = bold_img.affine.copy()
                        aparc_img = nib.load(aparc_tmp)
                        mriqc = json.loads(mriqc_tmp.read_text(encoding="utf-8"))

                        rig, dice_before, dice_after = h1a.fit_causal_rigid_epi_to_t1_mask(
                            bold_4d[..., 0], epi_affine, t1_mask_data, t1_mask_affine
                        )
                        rig_pert = pert_mat @ rig

                        ts_c0, st_c0 = h1a.extract_schaefer_native_causal(
                            bold_4d, epi_affine, rig, xfms, atlas_data, atlas_affine,
                            t1_mask_img=t1_mask_img, aparc_img=aparc_img,
                        )
                        lbl_c0 = extract_schaefer_labels_numpy(
                            bold_4d.shape[:3], epi_affine, rig, xfms, atlas_data, atlas_affine
                        )
                        ts_c1, lbl_c1, st_c1 = extract_schaefer_via_simpleitk(
                            bold_tmp, atlas_tmp, xfm_tmp, rig, bold_4d
                        )
                        ts_c2, st_c2 = h1a.extract_schaefer_native_causal(
                            bold_4d, epi_affine, np.eye(4), xfms, atlas_data, atlas_affine,
                            t1_mask_img=t1_mask_img, aparc_img=aparc_img,
                        )
                        ts_c3, st_c3 = h1a.extract_schaefer_native_causal(
                            bold_4d, epi_affine, rig_pert, xfms, atlas_data, atlas_affine,
                            t1_mask_img=t1_mask_img, aparc_img=aparc_img,
                        )
                        ts_c4_full, cnt_c4 = extract_aparcaseg_cortical_ts(
                            bold_4d, epi_affine, rig, aparc_img, cortical_ids=dk_ids
                        )
                        aparc_all_counts.append(cnt_c4)
                        aparc_raw_ts.append((sub, ses, ts_c4_full, cnt_c4))

                        # C0 vs C1 voxel label parity & timeseries correlation
                        mask_nz = (lbl_c0 > 0) | (lbl_c1 > 0)
                        c1_vox_match = float(np.mean(lbl_c0[mask_nz] == lbl_c1[mask_nz])) if np.any(mask_nz) else 0.0
                        c1_bin_dice = float(2.0 * np.sum((lbl_c0 > 0) & (lbl_c1 > 0)) / max(np.sum(lbl_c0 > 0) + np.sum(lbl_c1 > 0), 1))
                        ts_corrs = [
                            float(np.corrcoef(ts_c0[2:, pid], ts_c1[2:, pid])[0, 1])
                            for pid in range(100)
                            if np.std(ts_c0[2:, pid]) > 1e-9 and np.std(ts_c1[2:, pid]) > 1e-9
                        ]
                        c3_corrs = [
                            float(np.corrcoef(ts_c0[2:, pid], ts_c3[2:, pid])[0, 1])
                            for pid in range(100)
                            if np.std(ts_c0[2:, pid]) > 1e-9 and np.std(ts_c3[2:, pid]) > 1e-9
                        ]

                        # Level-2 Causality check in-place on bold_4d (+1e5 at t>=200) after C0..C4 complete
                        bold_shape = list(bold_4d.shape)
                        bold_4d[..., 200:] += np.float32(1.0e5)
                        rig_p, _, _ = h1a.fit_causal_rigid_epi_to_t1_mask(bold_4d[..., 0], epi_affine, t1_mask_data, t1_mask_affine)
                        ts_p, _ = h1a.extract_schaefer_native_causal(bold_4d, epi_affine, rig_p, xfms, atlas_data, atlas_affine)
                        leak = float(np.max(np.abs(ts_p[:200] - ts_c0[:200])))

                        dummy = max(2, int(mriqc["dummy_trs"]))
                        for cf_k, cf_ts in (
                            ("C0_numpy_rigid", ts_c0),
                            ("C1_simpleitk_rigid", ts_c1),
                            ("C2_no_rigid", ts_c2),
                            ("C3_perturbed", ts_c3),
                        ):
                            raw_cf_series[cf_k].append({"subject": sub, "session": ses, "ts": cf_ts, "dummy": dummy})

                        row = {
                            "subject": sub,
                            "session": ses,
                            "shape": bold_shape,
                            "dummy_trs_mriqc": int(mriqc["dummy_trs"]),
                            "fd_mean": float(mriqc["fd_mean"]),
                            "rigid_shift_mm": float(np.linalg.norm(rig[:3, 3])),
                            "epi0_t1_dice_before": dice_before,
                            "epi0_t1_dice_after": dice_after,
                            "c0_covered": int(st_c0["covered_parcels_ge5vox"]),
                            "c1_covered": int(st_c1["covered_parcels_ge5vox"]),
                            "c2_covered": int(st_c2["covered_parcels_ge5vox"]),
                            "c3_covered": int(st_c3["covered_parcels_ge5vox"]),
                            "c0_aparc_cortex_dice": float(st_c0["schaefer_vs_aparcaseg_cortex_dice"]),
                            "c2_aparc_cortex_dice": float(st_c2["schaefer_vs_aparcaseg_cortex_dice"]),
                            "c3_aparc_cortex_dice": float(st_c3["schaefer_vs_aparcaseg_cortex_dice"]),
                            "c1_vs_c0_voxel_match_inside_mask": c1_vox_match,
                            "c1_vs_c0_mask_dice": c1_bin_dice,
                            "c1_vs_c0_ts_corr_mean": float(np.mean(ts_corrs)),
                            "c3_vs_c0_ts_corr_mean": float(np.mean(c3_corrs)),
                            "level2_max_leak_pre200": leak,
                            "elapsed_s": float(time.perf_counter() - t0),
                        }
                        scan_rows.append(row)
                        print(
                            f"[HNU1-BC] {sub} {ses}: cov(C0/C1/C2/C3)="
                            f"{row['c0_covered']}/{row['c1_covered']}/{row['c2_covered']}/{row['c3_covered']}, "
                            f"C1_ts_r={row['c1_vs_c0_ts_corr_mean']:.5f}, C3_ts_r={row['c3_vs_c0_ts_corr_mean']:.4f}, "
                            f"leak={leak:.1e}",
                            flush=True,
                        )
                    finally:
                        del bold_4d, bold_img, aparc_img, lbl_c0, lbl_c1
                        gc.collect()
                        for p in (bold_tmp, aparc_tmp, mriqc_tmp):
                            if p.exists():
                                p.unlink()
            finally:
                del xfms, t1_mask_data, t1_mask_img
                gc.collect()
                for p in (xfm_tmp, t1_mask_tmp):
                    if p.exists():
                        p.unlink()
    finally:
        if atlas_tmp.exists():
            atlas_tmp.unlink()

    # Common Schaefer columns across C0/C1/C2/C3 where variance > 1e-9 in every scan of that counterfactual
    innov_by_cf: dict[str, list[dict]] = {}
    for cf_k in ("C0_numpy_rigid", "C1_simpleitk_rigid", "C2_no_rigid", "C3_perturbed"):
        items = raw_cf_series[cf_k]
        valid_cols = np.all(np.stack([np.std(x["ts"][2:], axis=0) > 1e-9 for x in items], axis=0), axis=0)
        innov_by_cf[cf_k] = [
            {
                "subject": x["subject"],
                "session": x["session"],
                **fit_causal_ar1_innovations(x["ts"][:, valid_cols], dummy_trs=2, split_len=148),
            }
            for x in items
        ]

    # Common aparcaseg cortical columns with >= 5 voxels and nonzero variance across all 12 scans
    aparc_cols = [
        idx
        for idx, pid in enumerate(dk_ids)
        if all(cnt[pid] >= 5 for cnt in aparc_all_counts)
        and all(np.std(ts4[2:, idx]) > 1e-9 for _, _, ts4, _ in aparc_raw_ts)
    ]
    innov_by_cf["C4_fmriprep_aparcaseg"] = [
        {
            "subject": sub,
            "session": ses,
            **fit_causal_ar1_innovations(ts4[:, aparc_cols], dummy_trs=2, split_len=148),
        }
        for sub, ses, ts4, _ in aparc_raw_ts
    ]

    cf_summary = evaluate_counterfactual_stability(innov_by_cf)
    verdict = (
        "GO_HNU1_R_FREEZE_READY"
        if (
            all(r["level2_max_leak_pre200"] == 0.0 for r in scan_rows)
            and all(r["c1_vs_c0_ts_corr_mean"] >= 0.99 for r in scan_rows)
            and cf_summary["C0_numpy_rigid"]["self_minus_other_nll"] < 0.0
            and cf_summary["C1_simpleitk_rigid"]["self_minus_other_nll"] < 0.0
            and cf_summary["C4_fmriprep_aparcaseg"]["self_minus_other_nll"] < 0.0
        )
        else "REVIEW_REQUIRED"
    )

    out = {
        "schema": "magi_hg.hnu1_counterfactual_bc.results.v1",
        "scored": False,
        "dev_only": True,
        "retrospective": True,
        "promotion": "none",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_streamed_bytes": int(sum(r["bytes"] for r in receipts)),
        "receipts": receipts,
        "verdict": verdict,
        "counterfactual_summary": cf_summary,
        "scans": scan_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    res = run_counterfactual_audit(output_path=args.output)
    print(f"[HNU1-BC] verdict={res['verdict']}, bytes={res['total_streamed_bytes']}", flush=True)


if __name__ == "__main__":
    main()
