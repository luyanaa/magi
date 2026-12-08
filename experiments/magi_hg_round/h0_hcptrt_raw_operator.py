"""Research readout from delivered BIDS volumes; no session-level inputs are fitted."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import nibabel as nib
import numpy as np
from scipy import fft, ndimage as ndi
import SimpleITK as sitk

from .h0_hcptrt_projection import AuditError, _need


@dataclass(frozen=True)
class Index:
    offsets: np.ndarray
    ids: np.ndarray
    sizes: np.ndarray
    minimum: int
    fraction: float

    @classmethod
    def from_grid(cls, grid, count, spec):
        flat = np.ravel(grid, order="F")
        ids = np.flatnonzero(flat)
        groups = flat[ids].astype(np.intp) - 1
        sizes = np.bincount(groups, minlength=count)
        _need(len(sizes) == count, "A projected region ID is out of bounds")
        return cls(ids, groups, sizes, spec["min_voxels_per_group"], spec["min_valid_voxel_fraction"])

    def read(self, data, visible):
        values = data.ravel(order="F")[self.offsets]
        ok = visible.ravel(order="F")[self.offsets] & np.isfinite(values) & (values != 0)
        ids = self.ids[ok]
        counts = np.bincount(ids, minlength=len(self.sizes))
        sums = np.bincount(ids, weights=values[ok], minlength=len(self.sizes))
        valid = ((self.sizes >= self.minimum) & (counts >= self.minimum)
                 & (counts >= self.fraction * self.sizes))
        out = np.full(len(self.sizes), np.nan)
        np.divide(sums, counts, where=valid, out=out)
        return out


def native_grid(mask):
    """Eight predefined native octants, not homologous anatomical parcels."""
    x, y, z = (np.arange(n) >= n // 2 for n in mask.shape)
    ids = 1 + 4 * x[:, None, None] + 2 * y[None, :, None] + z[None, None, :]
    return np.where(mask, ids, 0)


def foreground(ref, spec):
    values = ref[ref > 0]
    _need(len(values) > 0, "No positive calibration signal")
    threshold = spec["mask_rel_threshold"] * np.percentile(values, spec["mask_q_percentile"])
    pieces, n = ndi.label(ref >= threshold)
    _need(n > 0, "Empty locked foreground mask")
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0
    mask = ndi.binary_fill_holes(pieces == sizes.argmax())
    _need(int(mask.sum()) >= spec["mask_min_voxels"], "Calibration foreground below the frozen volume floor")
    return mask


def itk_image(values, affine):
    """Nibabel x/y/z, RAS to ITK z/y/x memory and LPS physical coordinates."""
    lps = np.diag([-1., -1., 1., 1.]) @ np.asarray(affine)
    spacing = np.linalg.norm(lps[:3, :3], axis=0)
    _need(np.isfinite(lps).all() and np.all(spacing > 0), "Native/reference affine is invalid")
    direction = lps[:3, :3] / spacing
    _need(np.allclose(direction.T @ direction, np.eye(3), atol=1e-5, rtol=0), "Sheared NIfTI geometry is outside the rigid protocol")
    image = sitk.GetImageFromArray(values.transpose(2, 1, 0))
    image.SetSpacing(tuple(spacing))
    image.SetDirection(tuple(direction.ravel()))
    image.SetOrigin(tuple(lps[:3, 3]))
    return image


def xyz(image):
    return sitk.GetArrayFromImage(image).transpose(2, 1, 0)


def physical_centroid(mask, image):
    total = int(mask.sum())
    _need(total > 0, "Empty registration mask")
    xyz_idx = tuple(float(np.dot(np.arange(n), mask.sum(axis=axes)) / total)
                    for n, axes in zip(mask.shape, ((1, 2), (0, 2), (0, 1)), strict=True))
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(xyz_idx))


@dataclass(frozen=True)
class Template:
    t2: sitk.Image
    mask: sitk.Image
    labels: sitk.Image
    centroid: np.ndarray

    @classmethod
    def load(cls, anat, mask, labels):
        _need(anat.shape == mask.shape == labels.shape and len(anat.shape) == 3
              and np.allclose(anat.affine, mask.affine, atol=1e-5, rtol=0)
              and np.allclose(anat.affine, labels.affine, atol=1e-5, rtol=0), "MNI inputs do not share the same grid")
        label_values = np.asarray(labels.dataobj)
        _need(np.array_equal(np.unique(label_values), np.arange(101)), "Pinned Schaefer labels do not cover IDs 1–100")
        tissue = np.asarray(mask.dataobj) > 0
        t2 = itk_image(np.asarray(anat.dataobj, dtype=np.float32), anat.affine)
        return cls(t2, itk_image(tissue.astype(np.uint8), anat.affine),
                   itk_image(label_values.astype(np.uint16), anat.affine), physical_centroid(tissue, t2))


def grid_to_fixed(moving, fixed, transform):
    sampler = sitk.ResampleImageFilter()
    sampler.SetNumberOfWorkUnits(1)
    sampler.SetReferenceImage(fixed)
    sampler.SetInterpolator(sitk.sitkNearestNeighbor)
    sampler.SetDefaultPixelValue(0)
    sampler.SetTransform(transform)
    return xyz(sampler.Execute(moving))


def fit_template(ref, mask, affine, standard, reg_cfg, out_cfg):
    fixed = itk_image(ref, affine)
    centroid = physical_centroid(mask, fixed)
    translate = standard.centroid - centroid
    seed_pose = sitk.Euler3DTransform()
    seed_pose.SetCenter(tuple(centroid))
    seed_pose.SetTranslation(tuple(translate))
    reg = sitk.ImageRegistrationMethod()
    reg.SetNumberOfWorkUnits(1)
    reg.SetMetricAsMattesMutualInformation(reg_cfg["mattes_bins"])
    reg.SetMetricFixedMask(itk_image(mask.astype(np.uint8), affine))
    reg.SetMetricMovingMask(standard.mask)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(reg_cfg["sampling_fraction"], reg_cfg["seed"])
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(reg_cfg["shrink_factors"])
    reg.SetSmoothingSigmasPerLevel(reg_cfg["smoothing_sigmas_mm"])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsRegularStepGradientDescent(reg_cfg["step_mm"], reg_cfg["min_step_mm"], reg_cfg["iterations_per_level"])
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(seed_pose, inPlace=True)
    try:
        reg.Execute(fixed, standard.t2)
    except RuntimeError:
        raise AuditError("Pinned rigid optimizer could not register the calibration reference") from None
    params = np.asarray(seed_pose.GetParameters())
    _need(np.isfinite(params).all(), "Rigid optimizer returned a nonfinite transform")
    atlas_on_grid = grid_to_fixed(standard.labels, fixed, seed_pose)
    warped_mask = grid_to_fixed(standard.mask, fixed, seed_pose) > 0
    denom = int(mask.sum()) + int(warped_mask.sum())
    dice = 2 * int((mask & warped_mask).sum()) / denom
    atlas_readout = Index.from_grid(np.where(mask, atlas_on_grid, 0), out_cfg["atlas_count"], out_cfg)
    angles = float(np.abs(params[:3]).max())
    shift = float(np.linalg.norm(params[3:] - translate))
    good = (dice >= reg_cfg["dice_min"] and angles <= reg_cfg["angle_abs_max_rad"]
            and shift <= reg_cfg["max_translation_delta_mm"] and np.all(atlas_readout.sizes >= atlas_readout.minimum))
    info = {"coarse_gate_pass": bool(good), "mask_dice": dice, "supported_labels": int((atlas_readout.sizes >= atlas_readout.minimum).sum()),
            "min_support_voxels": int(atlas_readout.sizes.min()), "angle_max_abs_rad": angles,
            "translation_delta_from_centroid_mm": shift}
    return atlas_readout, params, info


def hann(shape):
    a, b, c = (np.hanning(n).astype(np.float32) for n in shape)
    return a[:, None, None] * b[None, :, None] * c[None, None, :]


def spectrum(volume, taper, sigma):
    windowed = volume - ndi.gaussian_filter(volume, sigma, mode="nearest")
    windowed *= taper
    return fft.rfftn(windowed, workers=1)


def phase_shift(ref_fft, volume, taper, sigma):
    # Sign is the translation to apply to the moving frame, not its apparent motion.
    cross = ref_fft * np.conj(spectrum(volume, taper, sigma))
    scale = np.abs(cross)
    eps = float(scale.max()) * 1e-6
    if eps == 0:
        return None
    good = scale > eps
    np.divide(cross, scale, out=cross, where=good)
    cross[~good] = 0
    peak = fft.irfftn(cross, s=volume.shape, workers=1)
    pos = np.array(np.unravel_index(int(peak.argmax()), volume.shape))
    n = np.array(volume.shape)
    return np.where(pos > n // 2, pos - n, pos)


def translate_nonwrap(frame, shift):
    result = np.zeros_like(frame)
    valid = np.zeros(frame.shape, dtype=bool)
    src = tuple(slice(max(0, -int(k)), min(n, n - int(k))) for n, k in zip(frame.shape, shift, strict=True))
    dst = tuple(slice(s.start + int(k), s.stop + int(k)) for s, k in zip(src, shift, strict=True))
    result[dst] = frame[src]
    valid[dst] = True
    return result, valid


def fingerprint(*arrays):
    digest = sha256()
    for item in arrays:
        arr = np.ascontiguousarray(item)
        digest.update(str((arr.shape, arr.dtype.str)).encode())
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


@dataclass
class Replay:
    native: np.ndarray
    atlas: np.ndarray
    shift: np.ndarray
    release_s: np.ndarray
    state: np.ndarray
    requested: list[int]
    fit_info: dict


def replay(frame_at, availability, affine, tr_s, standard, spec):
    """Rebuild calibration on each replay. frame_at is never called for an absent index."""
    n = len(availability)
    start, stop = spec["fit_window_half_open"]
    cfg = spec["readout"]
    raw_shape = spec["shape"][:3]
    trace = Replay(np.full((n, cfg["native_count"]), np.nan), np.full((n, cfg["atlas_count"]), np.nan),
                   np.full((n, 3), np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int8), [], {})
    if n < stop:  # No emission until the fixed calibration edge is available.
        return trace

    def get(i):
        _need(0 <= i < n and availability[i], "Attempted an unavailable raw volume read")
        trace.requested.append(i)
        frame = np.asarray(frame_at(i), dtype=np.float32)
        _need(frame.shape == tuple(raw_shape), "Native volume geometry changed")
        return frame

    seed = []
    for i in range(start, stop):
        if availability[i]:
            frame = get(i)
            if np.isfinite(frame).all():
                seed.append(frame)
    _need(len(seed) >= spec["minimum_available_fit_volumes"], "Not enough delivered finite calibration volumes")
    reference = np.median(np.stack(seed), axis=0, overwrite_input=True)
    num_seed = len(seed)
    del seed
    mask = foreground(reference, spec["calibration"])
    native = Index.from_grid(native_grid(mask), cfg["native_count"], cfg)
    trace.fit_info = {"fit_volumes_used": num_seed, "mask_voxels": int(mask.sum()),
                      "native_min_support": int(native.sizes.min()), "calibration_fingerprint": fingerprint(reference, mask)}
    atlas = None
    if standard is not None:
        try:
            atlas, pose, info = fit_template(reference, mask, affine, standard, spec["registration"], cfg)
            trace.fit_info["atlas"] = {**info, "fingerprint": fingerprint(pose, atlas.offsets, atlas.ids)}
        except AuditError as exc:
            trace.fit_info["atlas"] = {"coarse_gate_pass": False, "reason": str(exc)}
    else:
        trace.fit_info["atlas"] = {"coarse_gate_pass": False, "reason": "pinned_templates_unavailable"}

    taper = hann(reference.shape)
    sigma = spec["motion"]["highpass_sigma_voxels"]
    ref_fft = spectrum(reference, taper, sigma)
    motion_limit = spec["motion"]["max_abs_shift_voxels"]
    for i in range(stop, n):
        if not availability[i]:
            continue
        frame = get(i)
        if not np.isfinite(frame).all():
            trace.state[i] = 1
            continue
        motion = phase_shift(ref_fft, frame, taper, sigma)
        if motion is None or np.any(np.abs(motion) > motion_limit):
            trace.state[i] = 2
            continue
        observed, support = translate_nonwrap(frame, motion)
        trace.shift[i] = motion
        trace.state[i] = 3
        trace.release_s[i] = (i + 1) * tr_s
        trace.native[i] = native.read(observed, support)
        if atlas is not None:
            trace.atlas[i] = atlas.read(observed, support)
    return trace


def _diff(a, b):
    mask = np.isfinite(a)
    same = np.array_equal(mask, np.isfinite(b))
    return {"same_finite_mask": bool(same), "compared_values": int(mask.sum()) if same else 0,
            "max_abs_delta": float(np.max(np.abs(a[mask] - b[mask]))) if same and mask.any() else None}


def compare(reference, trial, n, tol):
    native = _diff(reference.native[:n], trial.native[:n])
    atlas = _diff(reference.atlas[:n], trial.atlas[:n])
    state = (np.array_equal(reference.state[:n], trial.state[:n])
             and np.array_equal(reference.release_s[:n], trial.release_s[:n], equal_nan=True)
             and np.array_equal(reference.shift[:n], trial.shift[:n], equal_nan=True)
             and reference.fit_info == trial.fit_info)
    def has_signal(which, attr):
        return (which["same_finite_mask"] and which["max_abs_delta"] is not None
                and which["max_abs_delta"] <= tol and np.isfinite(getattr(trial, attr)[:n]).all(axis=1).any())
    return {"cut_half_open": n, "same_calibration_motion_acceptance_and_release": bool(state),
            "native": native, "atlas": atlas, "native_pass": bool(state and has_signal(native, "native")),
            "atlas_pass": bool(state and has_signal(atlas, "atlas"))}


def audit(frame_at, affine, tr_s, standard, spec):
    n, tol = spec["probe_frames"], spec["readout"]["max_abs_prefix_delta"]
    missing = set(spec["withheld_indices_zero_based"])
    available = np.array([i not in missing for i in range(n)])
    args = affine, tr_s, standard, spec
    base = replay(frame_at, available, *args)
    tests = []
    def check(name, trial, cut):
        _need(all(i not in missing for i in trial.requested), "A withheld frame was read")
        tests.append({"name": name, **compare(base, trial, cut, tol)})
    for cut in spec["prefix_cuts_half_open"]:
        def actual_prefix(i):
            _need(i < cut, "True truncation read into a hidden suffix")
            return frame_at(i)
        check("truncated", replay(actual_prefix, available[:cut], *args), cut)
        for literal, name in ((np.nan, "nan"), (1e6, "large")):
            replacement = np.broadcast_to(np.float32(literal), tuple(spec["shape"][:3]))
            check(f"future_{name}", replay(lambda i: replacement if i >= cut else frame_at(i), available, *args), cut)
    for literal, name in ((np.nan, "nan"), (1e6, "large")):
        replacement = np.broadcast_to(np.float32(literal), tuple(spec["shape"][:3]))
        check(f"withheld_{name}", replay(lambda i: replacement if i in missing else frame_at(i), available, *args), n)

    k = spec["gain_probe_frame"]
    gain = replay(lambda i: frame_at(i) * 1.25 if i == k else frame_at(i), available, *args)
    sensitivity = _diff(base.native[k], gain.native[k])
    delivered_control = bool(compare(base, gain, k, tol)["native_pass"] and sensitivity["max_abs_delta"] is not None
                             and sensitivity["max_abs_delta"] > tol)
    split = spec["prefix_cuts_half_open"][0]
    # Deliberately acausal positive control, never used by the estimator. Compare a
    # whole-probe mean after replacing observed suffix volumes with a constant.
    moments = np.fromiter((np.mean(frame_at(i), dtype=np.float64) for i in np.flatnonzero(available)), dtype=np.float64)
    edited = np.where(np.flatnonzero(available) >= split, 1e6, moments)
    acausal_detected = bool(abs(float(moments.mean() - edited.mean())) > tol)
    controls = delivered_control and acausal_detected
    motion = np.abs(base.shift[np.isfinite(base.shift)])
    return {"fit": base.fit_info, "audited_frames": n, "withheld_indices": sorted(missing),
            "delivered_gain_detected": delivered_control, "acausal_reference_detected": acausal_detected,
            "accepted_motion_frames": int((base.state == 3).sum()), "motion_cap_or_degenerate_rejections": int((base.state == 2).sum()),
            "native_full_frames": int(np.isfinite(base.native).all(axis=1).sum()), "atlas_full_frames": int(np.isfinite(base.atlas).all(axis=1).sum()),
            "max_abs_applied_translation_voxels": float(motion.max()) if motion.size else None, "interventions": tests,
            "native_prefix_pass": controls and all(t["native_pass"] for t in tests),
            "atlas_prefix_pass": controls and base.fit_info["atlas"]["coarse_gate_pass"] and all(t["atlas_pass"] for t in tests)}
