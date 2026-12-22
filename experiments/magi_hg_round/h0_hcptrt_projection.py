"""Fixed, per-volume Schaefer readout; upstream image preparation is out of scope."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
from io import BytesIO
from math import prod
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np


class AuditError(ValueError):
    """A locked H0 input or acceptance gate did not hold."""


def _need(condition, message):
    if not condition:
        raise AuditError(message)


def bold_shape(header, limits):
    shape = tuple(int(n) for n in header.get_data_shape())
    _need(len(shape) == 4 and all(n > 0 for n in shape), "Expected a nonempty four-dimensional BOLD image")
    _need(prod(shape[:3]) <= limits["max_frame_voxels"]
          and shape[-1] <= limits["max_frames"], "BOLD shape exceeds the locked processing cap")
    return shape


def nifti_clock(header, limits):
    shape = bold_shape(header, limits)
    spatial, temporal = header.get_xyzt_units()
    units = {"sec": 1., "msec": .001, "usec": .000001}
    _need(temporal in units, "NIfTI time units do not identify a physical TR")
    tr = float(header.get_zooms()[3]) * units[temporal]
    _need(np.isfinite(tr) and tr > 0, "NIfTI TR is invalid")
    return {"shape": list(shape), "time_unit": temporal, "spatial_unit": spatial,
            "tr_s": tr, "frames": shape[-1], "frame_coverage_s": shape[-1] * tr,
            "first_to_last_s": (shape[-1] - 1) * tr}


def native_header(gz_prefix: bytes, limits: dict) -> dict:
    with gzip.GzipFile(fileobj=BytesIO(gz_prefix)) as stream:
        raw = stream.read(544)
    _need(len(raw) >= 348, "Bounded native response does not include a NIfTI header")
    for cls, size, magic in ((nib.Nifti1Header, 348, b"n+1"), (nib.Nifti2Header, 540, b"n+2")):
        if len(raw) >= size and any(int.from_bytes(raw[:4], endian) == size for endian in ("little", "big")):
            header = cls(raw[:size])
            _need(bytes(header["magic"]).startswith(magic), "Native image is not single-file NIfTI")
            return nifti_clock(header, limits)
    raise AuditError("Unrecognized single-file NIfTI header")


def unpack_volume_series(compressed: Path, dest: Path, limit: int) -> nib.spatialimages.SpatialImage:
    # Use disk-backed volumes, not all-time get_fdata() nor repeated seeks through gzip.
    with gzip.open(compressed, "rb") as source, dest.open("xb") as out:
        remaining = limit
        while chunk := source.read(min(1 << 20, remaining + 1)):
            _need(len(chunk) <= remaining, "Uncompressed BOLD exceeds the locked limit")
            out.write(chunk)
            remaining -= len(chunk)
    return nib.load(dest, mmap="r")


def _affine(image):
    aff = image.affine
    header = image.header
    _need(aff is not None and np.isfinite(aff).all() and abs(np.linalg.det(aff[:3, :3])) > 1e-9
          and (int(header["qform_code"]) > 0 or int(header["sform_code"]) > 0),
          "No valid spatial transform coded in NIfTI")
    return aff


def _labels(image, count):
    data = np.asarray(image.dataobj)
    _need(data.ndim == 3 and np.array_equal(np.unique(data), np.arange(count + 1)),
          "Atlas grid does not carry background and every locked parcel ID")
    return data


@dataclass(frozen=True)
class Readout:
    shape: tuple[int, int, int]
    offsets: np.ndarray
    labels: np.ndarray
    sizes: np.ndarray
    min_nonzero: np.ndarray

    def project(self, frame):
        frame = np.asanyarray(frame)
        _need(frame.shape == self.shape, "Frame does not match the locked ROI grid")
        sample = frame.ravel(order="F")[self.offsets]
        count = len(self.sizes)
        nonzero = np.bincount(self.labels[np.isfinite(sample) & (sample != 0)], minlength=count)
        projected = np.bincount(self.labels, weights=sample, minlength=count) / self.sizes
        valid = (nonzero >= self.min_nonzero) & np.isfinite(projected)
        projected[~valid] = np.nan
        return projected


def build_readout(atlas, image, spec) -> Readout:
    count = spec["exact_labels"]
    _labels(atlas, count)
    atlas_aff = _affine(atlas)
    target_aff = _affine(image)
    shape = image.shape[:3]
    if shape == atlas.shape and np.array_equal(atlas_aff, target_aff):
        on_grid = atlas
    else:
        on_grid = resample_from_to(atlas, (shape, target_aff), order=0, mode="constant", cval=0)
    assignments = _labels(on_grid, count).ravel(order="F")
    offsets = np.flatnonzero(assignments)
    parcel_ids = assignments[offsets].astype(np.intp) - 1
    sizes = np.bincount(parcel_ids, minlength=count)
    _need(np.all(sizes >= spec["minimum_voxels_per_label_on_each_grid"]),
          "At least one parcel has fewer than the locked grid-support voxels")
    threshold = np.ceil(spec["minimum_nonzero_fraction_per_label_per_frame"] * sizes).astype(np.intp)
    return Readout(shape, offsets, parcel_ids, sizes, threshold)


def series(frame_at, readout, availability):
    projected = np.full((len(availability), len(readout.sizes)), np.nan)
    for frame in np.flatnonzero(availability):
        projected[frame] = readout.project(frame_at(frame))
    return projected


def prefix_audit(frame_at, readout, spec, n: int) -> dict:
    _need(n == spec["min_prefix_probe_frames"] and all(1 < cut < n for cut in spec["prefix_cuts_frames"]),
          "The prefix probe needs all locked volumes and a nonempty future")
    availability = np.ones(n, dtype=bool)
    reference = series(frame_at, readout, availability)
    availability[1] = False  # An in-prefix volume that was not delivered.
    masked = series(frame_at, readout, availability)
    _need(np.isnan(masked[1]).all() and np.array_equal(masked[availability], reference[availability], equal_nan=True),
          "Withheld-volume treatment changed another frame")
    probes = []
    for cut in spec["prefix_cuts_frames"]:
        replay = series(frame_at, readout, availability[:cut])
        rows = [replay]
        for replacement in (np.nan, 1e6):
            override = np.broadcast_to(replacement, readout.shape)
            rows.append(series(lambda j: override if j >= cut or j == 1 else frame_at(j),
                               readout, availability)[:cut])
        expected = masked[:cut]
        finite = np.isfinite(expected)
        same_masks = all(np.array_equal(np.isfinite(other), finite) for other in rows)
        max_delta = max(float(np.max(np.abs(other[finite] - expected[finite]), initial=0)) for other in rows) if same_masks else None
        probes.append({"cut_frames_half_open": cut, "same_finite_mask": same_masks,
                       "finite_parcel_values_in_prefix": int(finite.sum()), "max_absolute_difference": max_delta,
                       "pass": bool(finite.any() and same_masks and max_delta <= spec["max_absolute_prefix_difference"])})
    return {"withheld_probe_frame": 1, "frames_probed": n, "tests": probes,
            "pass": all(r["pass"] for r in probes)}


def longest_true_run(usable) -> int:
    edges = np.flatnonzero(np.diff(np.r_[False, usable, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def audit_derivative(image, atlas, clock, spec):
    readout = build_readout(atlas, image, spec)
    frame_at = image.dataobj.__getitem__
    # The public template transform is fixed; volume validity does not use a future image.
    def get(i):
        return frame_at((slice(None), slice(None), slice(None), i))
    n = image.shape[-1]
    usable = np.isfinite(series(get, readout, np.ones(n, dtype=bool))).all(axis=1)
    longest = longest_true_run(usable)
    prefix = (prefix_audit(get, readout, spec, spec["min_prefix_probe_frames"])
              if n >= spec["min_prefix_probe_frames"] else {"pass": False, "reason": "not_enough_volumes"})
    usable_s = longest * clock["tr_s"] if clock else None
    return {"parcels": len(readout.sizes), "min_voxels_per_parcel": int(readout.sizes.min()),
            "max_voxels_per_parcel": int(readout.sizes.max()), "voxel_sizes_mm": nib.affines.voxel_sizes(image.affine).tolist(),
            "usable_frames": int(usable.sum()), "longest_contiguous_usable_frames": longest,
            "longest_contiguous_usable_s": usable_s,
            "duration_pass": usable_s is not None and usable_s >= spec["min_contiguous_usable_s_per_run"],
            "adapter_prefix": prefix}
