#!/usr/bin/env python3
"""Audit the original 300-frame Toyoshima TDE-RICA MAT basis.

Only the reviewed numeric arrays, numeric sample index, and ordered-name cell
are selectively loaded. Other struct variables in the MAT file are not loaded.
No refit, sampling, bootstrap, or Monte Carlo is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft as scipy_fft
from scipy.optimize import linear_sum_assignment
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
TDE_RICA_ROOT = ROOT.parent / "TDE-RICA"
for path in (TDE_RICA_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tderica._project import project  # noqa: E402
from tderica._tde import delayembed  # noqa: E402

EXPECTED_MAT_SHA256 = "afedb959a31aaeb1884efb2b9db77c65d745d43ebcd2666e82615887dbaac8ec"
DRIVE_ITEM_ID = "16_shVWCL3t54-Z7_9Nf5Zy1dTxHAWVhd"
MAT_VARIABLES = (
    "coeffEmbed2",
    "compEmbed2",
    "tcrsN3",
    "strNamesOrdered",
    "idxAnimal",
)
WIDTH = 300


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    values = np.asarray(array)
    dtype = values.dtype.newbyteorder("<")
    canonical = np.asarray(values, dtype=dtype, order="F")
    digest = hashlib.sha256()
    digest.update(memoryview(canonical.ravel(order="F")).cast("B"))
    return digest.hexdigest()


def _decode_cell_names(cell: np.ndarray) -> list[str]:
    if cell.dtype.kind != "O":
        raise ValueError(f"strNamesOrdered must be a MATLAB cell, got {cell.dtype}")
    names: list[str] = []
    for item in cell.ravel(order="F"):
        value = np.asarray(item)
        if value.dtype.kind not in "US":
            raise ValueError(
                "strNamesOrdered contains a non-string cell entry; refusing to "
                f"interpret dtype {value.dtype}"
            )
        name = "".join(value.astype(str, copy=False).ravel(order="C")).strip()
        if not name:
            raise ValueError("strNamesOrdered contains an empty neuron name")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("strNamesOrdered contains duplicate neuron names")
    return names


def _load_reviewed_mat(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    file_sha = _sha256_file(path)
    if file_sha != EXPECTED_MAT_SHA256:
        raise ValueError(
            f"MAT SHA-256 mismatch: expected {EXPECTED_MAT_SHA256}, got {file_sha}"
        )
    loaded = loadmat(
        path,
        variable_names=list(MAT_VARIABLES),
        squeeze_me=False,
        struct_as_record=True,
        chars_as_strings=True,
        verify_compressed_data_integrity=True,
    )
    arrays = {name: loaded[name] for name in MAT_VARIABLES}
    expected_shapes = {
        "coeffEmbed2": (14, 300, 177),
        "compEmbed2": (5701, 24, 14),
        "tcrsN3": (6000, 177, 24),
        "strNamesOrdered": (177, 1),
        "idxAnimal": (1, 24),
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name} shape {arrays[name].shape} != {shape}")
    for name in ("coeffEmbed2", "compEmbed2", "tcrsN3"):
        if arrays[name].dtype != np.dtype("float64"):
            raise ValueError(f"{name} must be MATLAB double, got {arrays[name].dtype}")
    if not np.issubdtype(arrays["idxAnimal"].dtype, np.integer):
        raise ValueError(f"idxAnimal must be an integer MATLAB array, got {arrays['idxAnimal'].dtype}")
    if not np.isfinite(arrays["idxAnimal"]).all():
        raise ValueError("idxAnimal contains nonfinite values")
    names = _decode_cell_names(arrays["strNamesOrdered"])
    if len(names) != 177:
        raise ValueError(f"expected 177 ordered names, got {len(names)}")
    metadata = {
        "file_sha256": file_sha,
        "file_size_bytes": path.stat().st_size,
        "drive_item_id": DRIVE_ITEM_ID,
        "drive_view_url": f"https://drive.google.com/file/d/{DRIVE_ITEM_ID}/view",
        "selective_load_variables": list(MAT_VARIABLES),
        "excluded_object_variables": ["filesRawOrdered", "filesRaw"],
        "inventory_reviewed": [
            {"name": "filesRawOrdered", "shape": [24, 1], "class": "struct", "loaded": False},
            {"name": "idxAnimal", "shape": [1, 24], "class": str(arrays["idxAnimal"].dtype), "loaded": True},
            {"name": "filesRaw", "shape": [28, 1], "class": "struct", "loaded": False},
            {"name": "compEmbed2", "shape": [5701, 24, 14], "class": "double", "loaded": True},
            {"name": "coeffEmbed2", "shape": [14, 300, 177], "class": "double", "loaded": True},
            {"name": "tcrsN3", "shape": [6000, 177, 24], "class": "double", "loaded": True},
            {"name": "strNamesOrdered", "shape": [177, 1], "class": "cell", "loaded": True},
        ],
        "array_dtypes": {name: str(arrays[name].dtype) for name in MAT_VARIABLES},
        "array_sha256_f_order_little_endian_source_dtype": {
            name: _sha256_array(arrays[name])
            for name in ("coeffEmbed2", "compEmbed2", "tcrsN3", "idxAnimal")
        },
        "ordered_names_sha256_utf8_nul_separated": hashlib.sha256(
            "\0".join(names).encode("utf-8")
        ).hexdigest(),
        "ordered_names": names,
    }
    return arrays, metadata


def _lstsq_factors(
    coeff: np.ndarray, valid_channels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n_components, _, _ = coeff.shape
    basis = coeff[:, :, valid_channels].reshape(n_components, -1, order="C")
    if not np.isfinite(basis).all():
        raise ValueError("selected coefficient basis contains NaN or infinity")
    left, singular_values, _ = np.linalg.svd(basis, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0:
        raise ValueError("selected coefficient basis has zero numerical rank")
    rcond = np.finfo(np.float64).eps * max(basis.T.shape)
    keep = singular_values > singular_values[0] * rcond
    rank = int(np.count_nonzero(keep))
    gram = basis @ basis.T
    gram_pinv = (left[:, keep] / singular_values[keep] ** 2) @ left[:, keep].T
    retained = singular_values[keep]
    condition = float(retained[0] / retained[-1]) if rank else float("inf")
    return basis, gram_pinv, {
        "support_channels": int(np.count_nonzero(valid_channels)),
        "basis_columns": int(basis.shape[1]),
        "rank": rank,
        "lstsq_rcond": float(rcond),
        "smallest_retained_singular_value": float(retained[-1]) if rank else None,
        "largest_singular_value": float(retained[0]) if rank else None,
        "condition_basis": condition,
        "condition_gram": condition * condition,
        "gram_sha256_f_order_little_endian_float64": _sha256_array(gram),
        "gram_pseudoinverse_max_abs": float(np.max(np.abs(gram_pinv))),
    }


def _forward_cross_product(
    raw: np.ndarray,
    coeff: np.ndarray,
    valid_channels: np.ndarray,
    nfft: int,
    cached_coeff_fft: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute every E C.T row by linear convolution, without materializing E."""
    n_components, width, _ = coeff.shape
    valid_coeff = coeff[:, :, valid_channels]
    if cached_coeff_fft is None:
        coeff_fft = scipy_fft.rfft(
            valid_coeff[:, ::-1, :], n=nfft, axis=1, workers=1
        )
    else:
        coeff_fft = cached_coeff_fft
    raw_fft = scipy_fft.rfft(raw[:, valid_channels], n=nfft, axis=0, workers=1)
    cross_frequency = np.einsum(
        "fn,kfn->fk", raw_fft, coeff_fft, optimize=True
    )
    cross_full = scipy_fft.irfft(cross_frequency, n=nfft, axis=0, workers=1)
    n_windows = raw.shape[0] - width + 1
    cross = cross_full[width - 1 : width - 1 + n_windows, :]
    if cross.shape != (n_windows, n_components):
        raise ValueError(f"unexpected forward cross-product shape {cross.shape}")
    return cross, coeff_fft


def _project_recording(
    raw: np.ndarray,
    coeff: np.ndarray,
    *,
    cached_coeff_fft: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    n_frames, n_channels = raw.shape
    n_components, width, coeff_channels = coeff.shape
    if n_channels != coeff_channels or n_frames < width:
        raise ValueError("raw recording and coefficient dimensions do not match")
    if np.isinf(raw).any():
        raise ValueError("raw recording contains infinity; TDE-RICA project cannot handle it")
    valid_channels = ~np.isnan(raw).any(axis=0)
    if not valid_channels.any():
        raise ValueError("no valid channels in the raw recording")
    basis, gram_pinv, diagnostics = _lstsq_factors(coeff, valid_channels)
    gram = basis @ basis.T
    nfft = scipy_fft.next_fast_len(n_frames + width - 1)
    cross, coeff_fft = _forward_cross_product(
        raw, coeff, valid_channels, nfft, cached_coeff_fft
    )
    projected = cross @ gram_pinv
    diagnostics.update(
        {
            "n_frames": n_frames,
            "embedding_width": width,
            "n_windows": int(projected.shape[0]),
            "nfft": int(nfft),
            "window_order": "forward; E[t,p,n]=raw[t+p,n]",
            "flatten_order": "C; delay-major (delay,channel)",
            "projection_formula": "Z=(E C.T)(C C.T)^dagger with identical channel mask in E and C",
        }
    )
    return projected, cross, gram, diagnostics, coeff_fft


def _projector_residual(
    raw: np.ndarray,
    valid_channels: np.ndarray,
    projected: np.ndarray,
    cross: np.ndarray,
    gram: np.ndarray,
    width: int,
) -> dict[str, float]:
    n_frames = raw.shape[0]
    n_windows = n_frames - width + 1
    frame = np.arange(n_frames, dtype=np.int64)
    counts = np.minimum.reduce(
        (
            frame + 1,
            np.full(n_frames, width, dtype=np.int64),
            n_frames - frame,
            np.full(n_frames, n_windows, dtype=np.int64),
        )
    )
    selected = raw[:, valid_channels]
    embedded_norm_sq = float(np.sum(counts[:, None] * selected * selected))
    cross_term = float(np.sum(projected * cross))
    fitted_norm_sq = float(np.sum((projected @ gram) * projected))
    residual_sq = embedded_norm_sq - 2.0 * cross_term + fitted_norm_sq
    if residual_sq < 0 and abs(residual_sq) <= 1e-10 * max(embedded_norm_sq, 1.0):
        residual_sq = 0.0
    relative = float(np.sqrt(max(residual_sq, 0.0) / max(embedded_norm_sq, 1e-300)))
    orthogonality = projected @ gram - cross
    return {
        "embedded_frobenius_norm": float(np.sqrt(embedded_norm_sq)),
        "relative_reconstruction_residual": relative,
        "normal_equation_max_abs_residual": float(np.max(np.abs(orthogonality))),
        "normal_equation_relative_frobenius_residual": float(
            np.linalg.norm(orthogonality)
            / max(np.linalg.norm(cross), 1e-300)
        ),
    }


def _project_api_crosscheck(
    raw: np.ndarray,
    coeff: np.ndarray,
    valid_channels: np.ndarray,
    basis: np.ndarray,
    gram_pinv: np.ndarray,
    fft_projection: np.ndarray,
    starts: list[int],
    *,
    windows_per_check: int = 24,
) -> dict[str, Any]:
    width = coeff.shape[1]
    records: list[dict[str, Any]] = []
    for start in starts:
        stop = start + windows_per_check
        segment = raw[start : stop + width - 1, :]
        embedded = delayembed(segment, width)
        if not valid_channels.all():
            embedded[:, :, ~valid_channels] = np.nan
        api_projection = project(embedded, coeff)
        design = embedded[:, :, valid_channels].reshape(
            windows_per_check, -1, order="C"
        )
        cross = design @ basis.T
        gram_projection = cross @ gram_pinv
        expected = fft_projection[start:stop]
        records.append(
            {
                "start_window": start,
                "windows": windows_per_check,
                "project_vs_gram_max_abs": float(
                    np.max(np.abs(api_projection - gram_projection))
                ),
                "project_vs_fft_max_abs": float(
                    np.max(np.abs(api_projection - expected))
                ),
                "project_vs_fft_relative_frobenius": float(
                    np.linalg.norm(api_projection - expected)
                    / max(np.linalg.norm(api_projection), 1e-300)
                ),
            }
        )
    return {"implementation": "tderica._tde.delayembed + tderica._project.project", "checks": records}


def _comparison_metrics(actual: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(actual) & np.isfinite(reference)
    if not valid.any():
        return {"finite_pairs": 0, "max_abs": None, "rmse": None, "relative_frobenius": None}
    difference = actual[valid] - reference[valid]
    reference_values = reference[valid]
    return {
        "finite_pairs": int(valid.sum()),
        "max_abs": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "relative_frobenius": float(
            np.linalg.norm(difference) / max(np.linalg.norm(reference_values), 1e-300)
        ),
        "exact_equal": bool(np.array_equal(actual, reference, equal_nan=True)),
    }


def _component_alignment(
    projected: np.ndarray, archived: np.ndarray
) -> list[dict[str, float | int]]:
    left = projected.reshape(-1, projected.shape[-1])
    right = archived.reshape(-1, archived.shape[-1])
    valid_rows = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    left = left[valid_rows]
    right = right[valid_rows]
    left_centered = left - left.mean(axis=0, keepdims=True)
    right_centered = right - right.mean(axis=0, keepdims=True)
    numerator = left_centered.T @ right_centered
    denominator = np.sqrt(
        np.sum(left_centered * left_centered, axis=0)[:, None]
        * np.sum(right_centered * right_centered, axis=0)[None, :]
    )
    correlation = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )
    rows, cols = linear_sum_assignment(-np.abs(correlation))
    output: list[dict[str, float | int]] = []
    for row, col in zip(rows, cols):
        x = left[:, row]
        y = right[:, col]
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        scale = float(np.dot(x_centered, y_centered) / max(np.dot(x_centered, x_centered), 1e-300))
        intercept = float(y.mean() - scale * x.mean())
        residual = y - (scale * x + intercept)
        output.append(
            {
                "projected_component": int(row),
                "archived_component": int(col),
                "correlation": float(correlation[row, col]),
                "scale_archived_on_projected": scale,
                "intercept_archived_on_projected": intercept,
                "relative_frobenius_after_affine_alignment": float(
                    np.linalg.norm(residual) / max(np.linalg.norm(y - y.mean()), 1e-300)
                ),
            }
        )
    return output


def _read_current_sample(data_root: Path) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    manifest_path = data_root / "c_elegans_unified" / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        row = next((item for item in rows if item["sample_id"] == "toyoshima_salt__1"), None)
    if row is None:
        raise ValueError("toyoshima_salt__1 is absent from the unified manifest")
    manifest_root = manifest_path.parent
    calcium_path = (manifest_root / row["calcium_file"]).resolve()
    ids_path = (manifest_root / row["calcium_ids_file"]).resolve()
    stimulus_path = (manifest_root / row["stimulus_file"]).resolve()
    trials_path = (manifest_root / row["stimulus_trials_file"]).resolve()
    calcium_file = np.load(calcium_path, allow_pickle=False)
    ids = [line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stimulus = np.load(stimulus_path, allow_pickle=False)
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    frames = int(row["calcium_frame_count"])
    channels = int(row["calcium_channel_count"])
    if calcium_file.ndim != 2 or len(ids) != channels:
        raise ValueError(f"unexpected current sample calcium shape/order: {calcium_file.shape}, {len(ids)} names")
    if calcium_file.shape == (channels, frames):
        calcium = np.asarray(calcium_file.T, dtype=np.float64)
        calcium_file_axis_order = "(channel,frame)"
    elif calcium_file.shape == (frames, channels):
        calcium = np.asarray(calcium_file, dtype=np.float64)
        calcium_file_axis_order = "(frame,channel)"
    else:
        raise ValueError(f"calcium file shape {calcium_file.shape} does not match manifest {frames} frames x {channels} channels")
    valid_trials = [
        (int(start), int(stop))
        for start, stop in trials
        if 0 <= int(start) < int(stop) <= calcium.shape[0]
    ]
    trial_summary = {
        "count": len(trials),
        "valid_count": len(valid_trials),
        "first_interval": valid_trials[0] if valid_trials else None,
        "last_interval": valid_trials[-1] if valid_trials else None,
        "all_intervals_valid": len(valid_trials) == len(trials),
        "contiguous": all(
            valid_trials[index][1] == valid_trials[index + 1][0]
            for index in range(len(valid_trials) - 1)
        ),
    }
    metadata = {
        "sample_id": row["sample_id"],
        "subject": row["subject"],
        "source_dataset": row["source_dataset"],
        "source_sample_id": row["source_sample_id"],
        "source_recording_id": row["source_source_recording_id"],
        "condition": row["condition"],
        "rate_hz": float(row["rate_hz"]),
        "dt_s": float(row["dt_s"]),
        "frames": frames,
        "channels": channels,
        "calcium_file_shape": list(calcium_file.shape),
        "calcium_file_axis_order": calcium_file_axis_order,
        "analysis_axis_order": "(frame,channel)",
        "calcium_sha256": _sha256_file(calcium_path),
        "calcium_ids_sha256": _sha256_file(ids_path),
        "stimulus_shape": list(stimulus.shape),
        "stimulus_dtype": str(stimulus.dtype),
        "stimulus_sha256": _sha256_file(stimulus_path),
        "stimulus_trials_sha256": _sha256_file(trials_path),
        "stimulus_trial_summary": trial_summary,
        "frame_index_base": (
            int(row["source_frame_index_base"])
            if row["source_frame_index_base"].strip()
            else None
        ),
        "frame_index_base_raw": row["source_frame_index_base"],
        "raw_file": str(calcium_path),
        "ids_file": str(ids_path),
    }
    return np.asarray(calcium, dtype=np.float64), ids, metadata


def _raw_sample_match(
    current: np.ndarray,
    current_names: list[str],
    original: np.ndarray,
    names: list[str],
    animal_ids: np.ndarray,
) -> dict[str, Any]:
    position = {name: index for index, name in enumerate(names)}
    missing = [name for name in current_names if name not in position]
    if missing:
        return {
            "status": "name_mapping_incomplete",
            "missing_names": missing,
            "matched_channel_count": len(current_names) - len(missing),
        }
    original_indices = np.asarray([position[name] for name in current_names], dtype=np.int64)
    if original.shape[0] != current.shape[0]:
        return {"status": "frame_count_mismatch", "original_frames": original.shape[0], "current_frames": current.shape[0]}
    records: list[dict[str, Any]] = []
    for sample_index in range(original.shape[2]):
        candidate = original[:, original_indices, sample_index]
        metrics = _comparison_metrics(candidate, current)
        animal = float(animal_ids.ravel(order="F")[sample_index])
        records.append(
            {
                "sample_index_zero_based": sample_index,
                "idxAnimal_value": animal,
                **metrics,
            }
        )
    best = min(records, key=lambda record: record["rmse"] if record["rmse"] is not None else float("inf"))
    return {
        "status": "matched" if best["exact_equal"] else "closest_candidate_only",
        "ordered_name_match_count": len(current_names),
        "original_channel_indices_zero_based": original_indices.tolist(),
        "best_match": best,
        "all_samples": records,
    }


def run_audit(mat_path: Path, data_root: Path) -> dict[str, Any]:
    current, current_names, current_meta = _read_current_sample(data_root)
    arrays, source = _load_reviewed_mat(mat_path)
    coeff = arrays["coeffEmbed2"]
    archived = arrays["compEmbed2"]
    raw_all = arrays["tcrsN3"]
    names = source.pop("ordered_names")
    source["ordered_neuron_names"] = names
    animal_ids = arrays["idxAnimal"]
    raw_match = _raw_sample_match(current, current_names, raw_all, names, animal_ids)

    n_frames, _, n_samples = raw_all.shape
    n_components = coeff.shape[0]
    n_windows = n_frames - WIDTH + 1
    if archived.shape != (n_windows, n_samples, n_components):
        raise ValueError(f"compEmbed2 axes do not match forward windows: {archived.shape}")
    if np.isinf(raw_all).any() or not np.isfinite(coeff).all():
        raise ValueError("source raw/basis arrays contain infinity or nonfinite coefficients")

    all_projected = np.full_like(archived, np.nan)
    per_sample: list[dict[str, Any]] = []
    fft_cache_mask: tuple[int, ...] | None = None
    fft_cache: np.ndarray | None = None
    api_crosscheck: dict[str, Any] | None = None
    subset_projection: dict[str, Any] | None = None
    current_mapping = raw_match.get("original_channel_indices_zero_based", [])

    for sample_index in range(n_samples):
        raw = raw_all[:, :, sample_index]
        valid_channels = ~np.isnan(raw).any(axis=0)
        if not valid_channels.any():
            archived_values = archived[:, sample_index, :]
            projection_metrics = _comparison_metrics(
                all_projected[:, sample_index, :], archived_values
            )
            projection_metrics["archived_finite_values"] = int(
                np.isfinite(archived_values).sum()
            )
            per_sample.append(
                {
                    "sample_index_zero_based": sample_index,
                    "idxAnimal_value": float(
                        animal_ids.ravel(order="F")[sample_index]
                    ),
                    "projection": {
                        "status": "unavailable_no_valid_channels",
                        "support_channels": 0,
                        "n_frames": n_frames,
                        "embedding_width": WIDTH,
                        "n_windows": n_windows,
                    },
                    "projection_vs_compEmbed2": projection_metrics,
                }
            )
            continue
        mask_key = tuple(np.flatnonzero(valid_channels).tolist())
        cached_fft = fft_cache if mask_key == fft_cache_mask else None
        projected, cross, gram, diagnostics, coeff_fft = _project_recording(
            raw, coeff, cached_coeff_fft=cached_fft
        )
        if cached_fft is None:
            fft_cache_mask, fft_cache = mask_key, coeff_fft
        all_projected[:, sample_index, :] = projected
        archived_values = archived[:, sample_index, :]
        per_sample.append(
            {
                "sample_index_zero_based": sample_index,
                "idxAnimal_value": float(animal_ids.ravel(order="F")[sample_index]),
                "projection": diagnostics,
                "projection_vs_compEmbed2": _comparison_metrics(projected, archived_values),
            }
        )
        if api_crosscheck is None:
            _, gram_pinv, _ = _lstsq_factors(coeff, valid_channels)
            basis = coeff[:, :, valid_channels].reshape(n_components, -1, order="C")
            starts = sorted(set((0, max((n_windows - 24) // 2, 0), max(n_windows - 24, 0))))
            api_crosscheck = _project_api_crosscheck(
                raw,
                coeff,
                valid_channels,
                basis,
                gram_pinv,
                projected,
                starts,
            )
        if current_mapping and subset_projection is None:
            ordered_indices = np.asarray(current_mapping, dtype=np.int64)
            subset_coeff = coeff[:, :, ordered_indices]
            sub_projected, sub_cross, sub_gram, sub_diagnostics, _ = _project_recording(
                current, subset_coeff
            )
            sub_valid = ~np.isnan(current).any(axis=0)
            sub_basis, sub_gram_pinv, _ = _lstsq_factors(subset_coeff, sub_valid)
            sub_starts = sorted(set((0, max((n_windows - 24) // 2, 0), max(n_windows - 24, 0))))
            sub_api = _project_api_crosscheck(
                current,
                subset_coeff,
                sub_valid,
                sub_basis,
                sub_gram_pinv,
                sub_projected,
                sub_starts,
            )
            residual = _projector_residual(
                current,
                sub_valid,
                sub_projected,
                sub_cross,
                sub_gram,
                WIDTH,
            )
            subset_projection = {
                "applied_to_current_sample": current_meta["sample_id"],
                "original_basis_channel_indices_zero_based": np.asarray(current_mapping).tolist(),
                "ordered_names": current_names,
                "projection": sub_diagnostics,
                "residual_and_normal_equation_check": residual,
                "tderica_project_crosscheck": sub_api,
                "projection_sha256_f_order_little_endian_float64": _sha256_array(sub_projected),
                "cross_product_sha256_f_order_little_endian_float64": _sha256_array(sub_cross),
                "gram_sha256_f_order_little_endian_float64": _sha256_array(sub_gram),
                "tderica_project_exact_identity_required": False,
                "sample_overlap_note": (
                    "Exact raw sample match to the original 24-sample cohort; this is not independent held-out-subject validation."
                    if raw_match.get("status") == "matched"
                    else "No exact raw sample match was established; do not claim cohort overlap from this audit."
                ),
            }

    comparison = {
        "per_sample": per_sample,
        "global_projection_vs_compEmbed2": _comparison_metrics(all_projected, archived),
        "global_component_alignment": _component_alignment(all_projected, archived),
        "projected_array_sha256_f_order_little_endian_float64": _sha256_array(all_projected),
    }
    current_meta["original_177_neuron_name_mapping_and_raw_match"] = raw_match
    current_meta["time_alignment"] = {
        "status": "exact_neural_frame_values_match" if raw_match.get("status") == "matched" else raw_match.get("status"),
        "raw_frames": int(current.shape[0]),
        "raw_rate_hz": current_meta["rate_hz"],
        "raw_dt_s": current_meta["dt_s"],
        "stimulus_event_frame_intervals": current_meta["stimulus_trial_summary"],
        "mat_selected_arrays_include_stimulus_or_timestamps": False,
    }
    return {
        "audit": "original_tderica_mat_basis_identity",
        "scope": "Read-only deterministic source and projection audit; no refit, Monte Carlo, bootstrap, or trajectory generation.",
        "source": source,
        "axis_contract": {
            "coeffEmbed2": "(component, forward_delay, original_neuron)",
            "tcrsN3": "(frame, original_neuron, sample)",
            "compEmbed2": "(forward_window_start, sample, component)",
            "strNamesOrdered": "(original_neuron, 1) MATLAB cell; verified unique ordered primitive strings",
            "forward_window_rule": "E[t,p,n]=tcrsN3[t+p,n,s], width 300, yielding 5701 rows",
            "flatten_rule": "C-order over (delay,neuron), delay-major; matches reviewed TDE-RICA project implementation",
        },
        "tderica_implementation_crosscheck": api_crosscheck,
        "archived_occurrence_comparison": comparison,
        "current_e1_sample_mapping": current_meta,
        "original_basis_50_channel_projection": subset_projection,
        "reference_decision": {
            "original_mat_basis_role": "primary paper-alignment reference, subject to the recorded 177-neuron/source checks",
            "existing_50x30_train_only_rica_role": "independent legacy-method control; not a substitute for coeffEmbed2",
            "legacy_n2_h3_canonical_interpretation": "withheld",
            "monte_carlo_or_refit": "HOLD",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mat",
        type=Path,
        default=ROOT.parent / "test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT.parent / "data_ladder",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "closure" / "toyoshima_original_basis_identity.json",
    )
    args = parser.parse_args()
    report = run_audit(args.mat, args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(args.output),
        "mat_sha256": report["source"]["file_sha256"],
        "raw_mapping_status": report["current_e1_sample_mapping"]["original_177_neuron_name_mapping_and_raw_match"]["status"],
        "best_raw_sample": report["current_e1_sample_mapping"]["original_177_neuron_name_mapping_and_raw_match"].get("best_match"),
        "global_reprojection_relative_frobenius": report["archived_occurrence_comparison"]["global_projection_vs_compEmbed2"]["relative_frobenius"],
        "subset_rank": (report["original_basis_50_channel_projection"] or {}).get("projection", {}).get("rank"),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
